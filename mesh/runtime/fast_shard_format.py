"""Torch-free validation of raw and losslessly compacted checkpoint containers."""
from __future__ import annotations
import math

MAGIC_V1=b'MESHFASTSHARD1\n'
MAGIC_V2=b'MESHFASTSHARD2\n'
ITEM_BYTES={'bfloat16':2,'float16':2,'float32':4,'float64':8,'int64':8,'int32':4,'int16':2,'int8':1,'uint8':1,'bool':1}


def validate_index(index,version=1):
    if not isinstance(index,dict):raise ValueError('fast shard index must be mapping')
    seen={};cursor=0
    for key,meta in index.items():
        if not isinstance(key,str) or not isinstance(meta,dict):raise ValueError('invalid fast shard entry')
        shape=meta.get('shape');dtype=meta.get('dtype')
        if dtype not in ITEM_BYTES or not isinstance(shape,list) or any(type(x)is not int or x<0 for x in shape):raise ValueError('invalid fast shard shape/dtype')
        raw_bytes=math.prod(shape)*ITEM_BYTES[dtype]
        size=meta.get('nbytes');offset=meta.get('offset')
        if type(size)is not int or size<0 or type(offset)is not int or offset!=cursor:raise ValueError('invalid fast shard physical extent')
        encoding=meta.get('encoding','raw')
        if version==1 and encoding!='raw':raise ValueError('v1 cannot encode compact tensor')
        if encoding=='raw':
            if size!=raw_bytes:raise ValueError('fast shard raw byte count mismatch')
        elif version==2 and encoding=='zero_blocks_v1':
            if meta.get('raw_nbytes')!=raw_bytes:raise ValueError('logical tensor extent mismatch')
            ranges=meta.get('nonzero_ranges')
            if not isinstance(ranges,list):raise ValueError('missing nonzero ranges')
            last=0;stored=0
            for pair in ranges:
                if not isinstance(pair,list) or len(pair)!=2:raise ValueError('invalid nonzero range')
                start,length=pair
                if type(start)is not int or type(length)is not int or length<=0 or start<last or start+length>raw_bytes:raise ValueError('invalid or overlapping nonzero range')
                last=start+length;stored+=length
            if stored!=size:raise ValueError('compressed extent mismatch')
        elif version==2 and encoding=='alias_v1':
            target=seen.get(meta.get('alias'))
            if size!=0 or target is None or target['shape']!=shape or target['dtype']!=dtype or meta.get('raw_nbytes')!=raw_bytes:raise ValueError('invalid prior tensor alias')
        else:raise ValueError('unknown fast shard encoding')
        seen[key]=meta;cursor+=size
    return cursor
