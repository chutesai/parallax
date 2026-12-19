/* Optional canonical encoding math, using the CPython stable ABI.
 * Only exact builtins enter the successful domain. Every other input returns
 * NULL so the original Python encoder retains its acceptance and errors.
 * PyDLL retains the GIL throughout traversal; no user conversion hook runs.
 * No Python object layout, authority state or encoding verdict is cached.
 */
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <float.h>
typedef struct {
 unsigned char *p;
 size_t n, cap;
 const unsigned char *expected;
 size_t expected_size;
 int different;
 int count_only;
} Buf;
static int put(Buf *b,const void *p,size_t n) {
 if(n>(size_t)PY_SSIZE_T_MAX-b->n)return 0;
 size_t end=b->n+n;
 if(b->count_only) {
  b->n=end;
  return 1;
 }
 if(b->expected) {
  /* Continue the encoder after mismatch, so a later unsupported value
   * still requests the original profile fallback. The caller holds the
   * exact bytes and the GIL throughout the same complete encoding. */
  if(!b->different && (end>b->expected_size ||
       (n && memcmp(b->expected+b->n,p,n)))) b->different=1;
  b->n=end;
  return 1;
 }
 if(end>b->cap) {
  size_t cap=b->cap?b->cap:64;
  while(cap<end) { if(cap>SIZE_MAX/2){cap=end;break;} cap*=2; }
  void *q=realloc(b->p,cap);if(!q)return 0;b->p=q;b->cap=cap;
 }
 if(n)memcpy(b->p+b->n,p,n);b->n=end;return 1;
}
static int head(Buf *b,unsigned m,uint64_t n) {
 unsigned char out[9];size_t count=1;
 if(n<24){out[0]=(unsigned char)((m<<5)|n);return put(b,out,1);}
 unsigned width=n<=UINT8_MAX?1:n<=UINT16_MAX?2:n<=UINT32_MAX?4:8;
 out[0]=(unsigned char)((m<<5)|(width==1?24:width==2?25:width==4?26:27));
 for(unsigned i=0;i<width;i++)out[count++]=(unsigned char)(n>>(8*(width-1-i)));
 return put(b,out,count);
}
static int exact(PyObject *v,PyTypeObject *wanted) {
 PyObject *t=PyObject_Type(v);if(!t)return 0;int yes=t==(PyObject*)wanted;Py_DecRef(t);return yes;
}
static int text(Buf *b,PyObject *v) {
 Py_ssize_t n;const char *p=PyUnicode_AsUTF8AndSize(v,&n);
 return p && n>=0 && head(b,3,(uint64_t)n) && put(b,p,(size_t)n);
}
typedef struct { Buf key;PyObject *value; } Entry;
static int compare(const void *ap,const void *bp) {
 const Buf *a=&((const Entry*)ap)->key,*b=&((const Entry*)bp)->key;
 size_t n=a->n<b->n?a->n:b->n;int c=n?memcmp(a->p,b->p,n):0;
 return c?c:a->n<b->n?-1:a->n>b->n?1:0;
}
/* For a text key, the canonical major-3 header increases strictly with
 * its UTF-8 byte length. Among equal lengths the header is identical.
 * Borrow immutable UTF-8 under the same PyDLL GIL as the complete walk. */
typedef struct {
 const char *utf8;
 Py_ssize_t length;
 PyObject *value;
} MapEntry;

static int compare_map_entries(const void *left, const void *right) {
 const MapEntry *a = left, *b = right;
 if (a->length != b->length) return a->length < b->length ? -1 : 1;
 return memcmp(a->utf8, b->utf8, (size_t)a->length);
}

static int enc(Buf *b,PyObject *v,unsigned depth) {
 PyObject *type=PyObject_Type(v);if(!type)return 0;
 int kind=type==(PyObject*)&PyBool_Type?1:type==(PyObject*)&PyLong_Type?2:
  type==(PyObject*)&PyBytes_Type?3:type==(PyObject*)&PyUnicode_Type?4:
  type==(PyObject*)&PyList_Type?5:type==(PyObject*)&PyDict_Type?6:0;
 Py_DecRef(type);
 if(kind==1){unsigned char x=PyObject_IsTrue(v)?0xf5:0xf4;return put(b,&x,1);}
 if(kind==2) {
  int overflow=0;long long s=PyLong_AsLongLongAndOverflow(v,&overflow);
  if(PyErr_Occurred())return 0;
  unsigned major=0;uint64_t n;
  if(overflow<0 || (overflow==0 && s<0)) {
   PyObject *inverse=PyNumber_Invert(v);if(!inverse)return 0;
   n=PyLong_AsUnsignedLongLong(inverse);Py_DecRef(inverse);major=1;
  } else n=PyLong_AsUnsignedLongLong(v);
  return !PyErr_Occurred() && head(b,major,n);
 }
 if(kind==3) {
  char *p;Py_ssize_t n;if(PyBytes_AsStringAndSize(v,&p,&n)<0)return 0;
  return n>=0 && head(b,2,(uint64_t)n) && put(b,p,(size_t)n);
 }
 if(kind==4)return text(b,v);
 if(kind==5) {
  if(depth>=8)return 0;Py_ssize_t n=PyList_Size(v);if(n<0 || !head(b,4,(uint64_t)n))return 0;
  for(Py_ssize_t i=0;i<n;i++){PyObject *item=PyList_GetItem(v,i);if(!item || !enc(b,item,depth+1))return 0;}
  return 1;
 }
 if(kind==6) {
  if (depth >= 8) return 0;
  Py_ssize_t n = PyDict_Size(v);
  if (n < 0 || (size_t)n > SIZE_MAX / sizeof(MapEntry)) return 0;
  MapEntry small[12];
  MapEntry *items = n <= 12 ? small : malloc((size_t)n * sizeof(*items));
  if (!items) return 0;
  Py_ssize_t pos = 0, count = 0;
  PyObject *key, *value;
  int sorted = 1;
  while (PyDict_Next(v, &pos, &key, &value)) {
   if (count >= n || !exact(key, &PyUnicode_Type)) break;
   MapEntry *entry = &items[count];
   entry->utf8 = PyUnicode_AsUTF8AndSize(key, &entry->length);
   if (!entry->utf8 || entry->length < 0) break;
   entry->value = value;
   if (sorted && count && compare_map_entries(entry - 1, entry) > 0) sorted = 0;
   count++;
  }
  int ok = count == n && head(b, 5, (uint64_t)n);
  if (ok && !sorted) qsort(items, (size_t)n, sizeof(*items), compare_map_entries);
  for (Py_ssize_t i = 0; ok && i < n; i++) {
   const MapEntry *entry = &items[i];
   ok = head(b, 3, (uint64_t)entry->length)
        && put(b, entry->utf8, (size_t)entry->length)
        && enc(b, entry->value, depth + 1);
  }
  if (items != small) free(items);
  return ok;
 }
 return 0;
}
/* Dense CPU coefficient math. A negative peak requests the original Python
 * path. Even once a non-finite float is found, check every remaining type. */
double mesh_wire_float_peak(PyObject *value) {
 if (!PyTuple_CheckExact(value)) return -1.0;
 double peak = 0.0;
 Py_ssize_t count = PyTuple_Size(value);
 for (Py_ssize_t i = 0; i < count; i++) {
  PyObject *item = PyTuple_GetItem(value, i);
  if (!PyFloat_CheckExact(item)) return -1.0;
  double magnitude = fabs(PyFloat_AsDouble(item));
  if (!isfinite(magnitude)) peak = INFINITY;
  else if (magnitude > peak) peak = magnitude;
 }
 return peak;
}

/* Only form the original ordered binary64 products here. Python owns sum(),
 * including the interpreter version's exact rounding of the reduction. */
Buf *mesh_wire_float_squares(PyObject *value, int exponent) {
 if (!PyTuple_CheckExact(value) || sizeof(double) != 8 || exponent < -1024 || exponent > 1073)
  return NULL;
 Py_ssize_t count = PyTuple_Size(value);
 if (count <= 0 || count > (1 << 21)) return NULL;
 Buf *out = calloc(1, sizeof(Buf));
 if (!out) return NULL;
 out->n = (size_t)count * sizeof(double);
 out->p = malloc(out->n);
 if (!out->p) { free(out); return NULL; }
 double *products = (double *)out->p;
 for (Py_ssize_t i = 0; i < count; i++) {
  PyObject *item = PyTuple_GetItem(value, i);
  if (!PyFloat_CheckExact(item)) { free(out->p); free(out); return NULL; }
  double x = PyFloat_AsDouble(item);
  if (exponent) x = ldexp(x, exponent);
  if (!isfinite(x)) { free(out->p); free(out); return NULL; }
  products[i] = x * x;
 }
 return out;
}

/* PyDLL holds the GIL; exact builtins call no user conversion hooks. */
Buf *mesh_wire_encode(PyObject *value) {
 Buf *out=calloc(1,sizeof(Buf));if(!out)return NULL;
 if(!enc(out,value,0)){PyErr_Clear();free(out->p);free(out);return NULL;}
 return out;
}
const void *mesh_wire_data(const Buf *b){return b->p;}
size_t mesh_wire_len(const Buf *b){return b->n;}
void mesh_wire_free(Buf *b){if(b){free(b->p);free(b);}}

/* Run the same full encoder for a sealed size check. An unsupported
 * value anywhere in the tree leaves error classification to Python. */
Py_ssize_t mesh_wire_encoded_size(PyObject *value) {
 Buf out = {.count_only=1};
 if(!enc(&out,value,0)){PyErr_Clear();return -1;}
 return (Py_ssize_t)out.n;
}

/* Perform the complete original encoding and equality walk on EACH call.
 * No tree, original bytes or equality verdict is retained. -1 means that
 * the optional backend cannot encode this value; the caller falls back.
 */
int mesh_wire_matches(PyObject *value,PyObject *raw) {
 if(!exact(raw,&PyBytes_Type)){PyErr_Clear();return -1;}
 char *p;Py_ssize_t n;
 if(PyBytes_AsStringAndSize(raw,&p,&n)<0){PyErr_Clear();return -1;}
 Buf out = {.expected=(const unsigned char*)p, .expected_size=(size_t)n};
 if (!enc(&out,value,0)) {PyErr_Clear();return -1;}
 return !out.different && out.n == (size_t)n;
}

/* Complete projection encoding/order walk on every invocation. Build ALL
 * keys before comparing, preserving missing-field/error precedence. */
int mesh_wire_iarray(PyObject *elements,PyObject *fields) {
 if(!exact(elements,&PyList_Type) || !exact(fields,&PyTuple_Type)){PyErr_Clear();return -1;}
 Py_ssize_t n=PyList_Size(elements),m=PyTuple_Size(fields);
 if(n<0 || m<0 || (size_t)n>SIZE_MAX/sizeof(Entry)){PyErr_Clear();return -1;}
 for(Py_ssize_t j=0;j<m;j++)if(!exact(PyTuple_GetItem(fields,j),&PyUnicode_Type)){PyErr_Clear();return -1;}
 Entry *keys=calloc(n?n:1,sizeof(Entry));if(!keys)return -1;
 int result=0;
 for(Py_ssize_t i=0;i<n;i++) {
  PyObject *row=PyList_GetItem(elements,i);
  if(!row || !exact(row,&PyDict_Type)){result=-1;break;}
  for(Py_ssize_t j=0;j<m;j++) {
   PyObject *value=PyDict_GetItemWithError(row,PyTuple_GetItem(fields,j));
   if(!value){result=PyErr_Occurred()?-1:1;break;}
   if(!enc(&keys[i].key,value,0)){result=-1;break;}
  }
  if(result)break;
 }
 if(!result)for(Py_ssize_t i=1;i<n;i++) {
  int order=compare(&keys[i],&keys[i-1]);
  if(!order){result=2;break;}
  if(order<0){result=3;break;}
 }
 for(Py_ssize_t i=0;i<n;i++)free(keys[i].key.p);
 free(keys);PyErr_Clear();return result;
}

uint32_t mesh_wire_abi(void){return 1;}
uint32_t mesh_wire_depth(void){return 8;}

/* Complete scalar field walk, with no retained input or verdict. Plans contain
 * only immutable schema structure. Unsupported values/failures use the original
 * Python checker, which owns error classification and precedence. */
int mesh_wire_scalar_fields(PyObject *value,PyObject *plan) {
 int ok=0;
 if(!exact(value,&PyDict_Type) || !exact(plan,&PyTuple_Type))goto done;
 Py_ssize_t count=PyTuple_Size(plan);
 for(Py_ssize_t i=0;i<count;i++) {
  PyObject *field=PyTuple_GetItem(plan,i);
  if(!exact(field,&PyTuple_Type) || (PyTuple_Size(field)!=5 && PyTuple_Size(field)!=6))goto done;
  PyObject *choices=NULL;
  if(PyTuple_Size(field)==6) {
   choices=PyTuple_GetItem(field,5);
   if(!exact(choices,&PyTuple_Type) || PyTuple_Size(choices)>128)goto done;
   for(Py_ssize_t j=0;j<PyTuple_Size(choices);j++) {
    PyObject *choice=PyTuple_GetItem(choices,j);
    if(!exact(choice,&PyBool_Type) && !exact(choice,&PyLong_Type)
       && !exact(choice,&PyUnicode_Type) && !exact(choice,&PyBytes_Type))goto done;
   }
  }
  PyObject *name=PyTuple_GetItem(field,0);
  if(!exact(name,&PyUnicode_Type))goto done;
  long kind=PyLong_AsLong(PyTuple_GetItem(field,1));
  long required=PyLong_AsLong(PyTuple_GetItem(field,2));
  long length=PyLong_AsLong(PyTuple_GetItem(field,3));
  long maximum=PyLong_AsLong(PyTuple_GetItem(field,4));
  if(PyErr_Occurred())goto done;
  PyObject *v=PyDict_GetItemWithError(value,name);
  if(!v){if(required || PyErr_Occurred())goto done;continue;}
  Py_ssize_t size=-1;
  if(kind<=2) {
   if(kind<0 || !exact(v,&PyLong_Type))goto done;
   unsigned long long n=PyLong_AsUnsignedLongLong(v);
   if(PyErr_Occurred() || (kind==2 && n>1000000))goto done;
  } else if(kind<=5) {
   if(!exact(v,&PyUnicode_Type))goto done;
   size=PyUnicode_GetLength(v);if(size<0)goto done;
   if(kind>=4) {
    Py_ssize_t bytes;const char *p=PyUnicode_AsUTF8AndSize(v,&bytes);
    if(!p || bytes!=(kind==4?32:64))goto done;
    for(Py_ssize_t j=0;j<bytes;j++)if(!((p[j]>='0' && p[j]<='9') || (p[j]>='a' && p[j]<='f')))goto done;
   }
  } else if(kind==7) {
   if(!exact(v,&PyBool_Type))goto done;
  } else if(kind==12) {
   if(!exact(v,&PyDict_Type))goto done;
   size=PyDict_Size(v);
  } else if(kind==6 || (kind>=8 && kind<=11)) {
   char *p;
   if(!exact(v,&PyBytes_Type) || PyBytes_AsStringAndSize(v,&p,&size)<0)goto done;
   if(kind==8 && (size!=34 || memcmp(p,"\x12\x20",2)))goto done;
   if(kind==9 && (size<2 || size>64))goto done;
   if(kind==10 && (size!=36 || memcmp(p,"\x01\x55\x12\x20",4)))goto done;
   if(kind==11 && size!=32)goto done;
  } else goto done;
  if((length>=0 && size!=length) || (maximum>=0 && (size<0 || size>maximum)))goto done;
  if(choices && PySequence_Contains(choices,v)!=1)goto done;
 }
 ok=1;
 done:PyErr_Clear();return ok;
}

/* Compare the complete nested typed encoding used for numerical checkpoint
 * metadata. Each child is itself canonical CBOR inside a byte string. Work
 * directly in the parent's immutable extent so no child payload is copied.
 * Unrecognized types, unordered input dicts and mismatches fall back to the
 * public Python encoder. This function returns success only on exact bytes.
 */
static int typed_match(Buf *wire, PyObject *value, unsigned depth);

static int typed_tag(Buf *wire, unsigned arity, const char *tag) {
    size_t n = strlen(tag);
    return head(wire, 4, arity) && head(wire, 3, n) && put(wire, tag, n) && !wire->different;
}

static int typed_child(Buf *wire, PyObject *value, unsigned depth,
                       const unsigned char **start, size_t *length) {
    if (wire->n >= wire->expected_size) return 0;
    unsigned code = wire->expected[wire->n];
    if ((code >> 5) != 2 || (code & 31) > 27) return 0;
    unsigned argument = code & 31;
    uint64_t size = argument;
    if (argument >= 24) {
        unsigned width = 1U << (argument - 24);
        if (width > wire->expected_size - wire->n - 1) return 0;
        size = 0;
        for (unsigned i = 0; i < width; ++i)
            size = (size << 8) | wire->expected[wire->n + 1 + i];
    }
    /* Write the canonical length back through the comparator. Nonminimal
     * lengths and overlarge extents fail before forming the subspan. */
    if (!head(wire, 2, size) || wire->different || size > wire->expected_size - wire->n) return 0;
    Buf child = {.expected = wire->expected + wire->n, .expected_size = (size_t)size};
    if (!typed_match(&child, value, depth + 1) || child.different || child.n != size) return 0;
    if (start) *start = child.expected;
    if (length) *length = child.n;
    wire->n += child.n;
    return 1;
}

static int typed_match(Buf *wire, PyObject *value, unsigned depth) {
    if (depth > 64) return 0;
    if (value == Py_None) return typed_tag(wire, 1, "none");
    if (exact(value, &PyBool_Type) || exact(value, &PyLong_Type) ||
        exact(value, &PyUnicode_Type) || exact(value, &PyBytes_Type))
        return typed_tag(wire, 2, "scalar") && enc(wire, value, 0) && !wire->different;
    if (exact(value, &PyFloat_Type)) {
        double number = PyFloat_AsDouble(value);
        if (!isfinite(number) || sizeof(number) != sizeof(uint64_t) || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024) return 0;
        uint64_t bits;
        memcpy(&bits, &number, sizeof(bits));
        unsigned char encoded[8];
        for (unsigned i = 0; i < 8; ++i) encoded[i] = (unsigned char)(bits >> (56 - 8*i));
        return typed_tag(wire, 2, "f64") && head(wire, 2, 8) &&
               put(wire, encoded, 8) && !wire->different;
    }
    int tuple = exact(value, &PyTuple_Type);
    if (tuple || exact(value, &PyList_Type)) {
        Py_ssize_t n = tuple ? PyTuple_Size(value) : PyList_Size(value);
        if (n < 0 || !typed_tag(wire, 2, tuple ? "tuple" : "list") ||
            !head(wire, 4, (uint64_t)n) || wire->different) return 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *item = tuple ? PyTuple_GetItem(value, i) : PyList_GetItem(value, i);
            if (!item || !typed_child(wire, item, depth, NULL, NULL)) return 0;
        }
        return 1;
    }
    if (!exact(value, &PyDict_Type)) return 0;
    Py_ssize_t n = PyDict_Size(value), position = 0;
    if (n < 0 || !typed_tag(wire, 2, "map") || !head(wire, 4, (uint64_t)n) || wire->different) return 0;
    const unsigned char *previous = NULL;
    size_t previous_size = 0;
    PyObject *key, *item;
    while (PyDict_Next(value, &position, &key, &item)) {
        const unsigned char *current;
        size_t size;
        if (!head(wire, 4, 2) || wire->different ||
            !typed_child(wire, key, depth, &current, &size)) return 0;
        if (previous) {
            int order = memcmp(previous, current, previous_size < size ? previous_size : size);
            if (order > 0 || (order == 0 && previous_size >= size)) return 0;
        }
        previous = current;
        previous_size = size;
        if (!typed_child(wire, item, depth, NULL, NULL)) return 0;
    }
    return 1;
}

int mesh_wire_typed_matches(PyObject *value, PyObject *raw) {
    if (!exact(raw, &PyBytes_Type)) return 0;
    char *data;
    Py_ssize_t n;
    if (PyBytes_AsStringAndSize(raw, &data, &n) < 0) { PyErr_Clear(); return 0; }
    Buf wire = {.expected = (const unsigned char *)data, .expected_size = (size_t)n};
    int same = typed_match(&wire, value, 0) && !wire.different && wire.n == (size_t)n;
    if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
    return same;
}

/* Copy only trees already returned by the canonical CBOR reader.  Keys are
 * exact text; bytes, integers, booleans and text are immutable. Never call a
 * user object's copy/hash protocol, or publish a partially copied container. */
static PyObject *clone_profile(PyObject *value, unsigned depth) {
    if (depth > mesh_wire_depth()) return NULL;
    PyObject *copy = NULL, *item, *child, *key;
    if (exact(value, &PyDict_Type)) {
        Py_ssize_t pos = 0;
        copy = PyDict_New();
        if (!copy) return NULL;
        while (PyDict_Next(value, &pos, &key, &item)) {
            if (!exact(key, &PyUnicode_Type)) goto failed;
            child = clone_profile(item, depth + 1);
            if (!child) goto failed;
            int ok = PyDict_SetItem(copy, key, child);
            Py_DecRef(child);
            if (ok < 0) goto failed;
        }
    } else if (exact(value, &PyList_Type)) {
        Py_ssize_t size = PyList_Size(value);
        copy = PyList_New(size);
        if (!copy) return NULL;
        for (Py_ssize_t i = 0; i < size; ++i) {
            item = PyList_GetItem(value, i);
            if (!item) goto failed;
            child = clone_profile(item, depth + 1);
            if (!child || PyList_SetItem(copy, i, child) < 0) goto failed;
        }
    } else if (value == Py_True || value == Py_False ||
               exact(value, &PyBytes_Type) || exact(value, &PyUnicode_Type) || exact(value, &PyLong_Type)) {
        Py_IncRef(value);
        return value;
    }
    return copy;
failed:
    Py_DecRef(copy);
    return NULL;
}

int mesh_wire_copy_profile(PyObject *value, PyObject *output) {
    if (!exact(output, &PyList_Type) || PyList_Size(output) != 0) return 0;
    PyObject *copy = clone_profile(value, 0);
    if (!copy) return 0;
    int ok = PyList_Append(output, copy);
    Py_DecRef(copy);
    return ok == 0;
}
