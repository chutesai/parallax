"""Exact live N queue bytes, rooted in its committed pending/admission rows."""
from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynStatus as D

KIND='cpu-faa-pending-keys'
RETENTION=S.Schema('cpu-faa-pending-retention',(
    S.F('v',S.UINT,choices=(1,)),S.F('run_genesis_id',S.HEX32),S.F('run_id',S.HEX32),S.F('lineage_id',S.HEX32),
    S.F('name',S.TSTR,choices=('indexer','router')),S.F('proposal',S.BSTR),S.F('guards',S.BSTR)),
    max_size=S.BULK_BYTES)


def retention_key(name):return 'root/aggregation/cpu-faa-pending-'+name


def retention(record,proposal,guards,*,run):
    L.work_policy(run)
    return RETENTION.encode(dict(v=1,**S.binding_of(run),name=record['name'],proposal=proposal,guards=guards))


def validate_retention(value,*,run,combined):
    """Authenticate an exact consumed N queue through its original T25 inputs."""
    L.work_policy(run)
    RETENTION.encode(value)  # Closed grammar and the original bulk cap.
    require(S.binding_of(value)==S.binding_of(run) and type(combined) is list,D.REFUSED_BINDING)
    name=value['name']
    rows={row['k']:row['row'] for row in combined
        if (row['domain'],row['partition'])==('services','0')}
    require('faa/'+name in rows and 'aggregation/'+name+'/1' in rows
        and retention_key(name) in rows,D.REFUSED_RECEIPT)
    root=S.RETENTION_ROOT.decode(rows[retention_key(name)])
    raw=RETENTION.encode(value)
    require((root['term'],root['pin_generation'],root['object'],root['root_kind'],root['cid'],root['source_decision'])
        ==(1,1,'cpu-faa-pending-'+name,'aggregation',ids.cid(raw),ids.sha256(raw)),D.REFUSED_DIGEST)
    record=S.FAA_RECORD_V2.decode(rows['faa/'+name])
    require(S.binding_of(record)==S.binding_of(run) and record['name']==name
        and (record['term'],record['version'],record['base'],record['round'],record['settlement'])
            ==(2,1,0,1,'canonical'),D.REFUSED_PREDECESSOR)
    proposal=S.CPU_FAA_ROUND_PROPOSAL.decode(value['proposal'])
    require(ids.cid(value['proposal'])==record['proposal_cid']
        and ids.sha256(value['proposal'])==record['proposal_digest'],D.REFUSED_DIGEST)
    aggregate_raw=rows['aggregation/'+name+'/1']
    aggregate=S.FAA_AGGREGATION_SET.decode(aggregate_raw)
    require(S.binding_of(proposal)==S.binding_of(aggregate)==S.binding_of(run)
        and (proposal['name'],proposal['version'],proposal['parent_cid'],proposal['state_cid'],
            proposal['accepted_set_cid'],proposal['aggregation_cid'])
            ==(name,1,record['source_cid'],record['state_cid'],record['accepted_set_cid'],ids.cid(aggregate_raw))
        and (aggregate['object_id'],aggregate['term'],aggregate['round_id'])==(name,2,1),D.REFUSED_BINDING)
    require(ids.cid(value['guards'])==aggregate['dependencies'],D.REFUSED_DIGEST)
    guards=cbor.decode(value['guards'])
    from mesh.discovery.records import validate_closure_schema
    validate_closure_schema('aggregation-dependencies',guards)
    previous=[dict(domain='services',partition='0',k=row['key'],row=row['value'])
        for row in guards if 'value' in row]
    pending=[row['row'] for row in previous if row['k']=='faa-pending/'+name]
    require(len(pending)==1,D.REFUSED_RECEIPT)
    pending=S.FAA_PENDING_V2.decode(pending[0])
    original(previous,run,pending)  # All original positive-queue/source checks.
    require(pending['name']==name and pending['count']==len(run['cpu_execution']['subjects'])
        and record['accepted_count']==pending['count'],D.REFUSED_RECEIPT)
    expected={(subject['participant_id'],1,1) for subject in run['cpu_execution']['subjects']}
    require(len(aggregate['entries'])==len(expected) and
        {(entry['participant_id'],entry['incarnation'],entry['sequence']) for entry in aggregate['entries']}==expected,
        D.REFUSED_RECEIPT)
    return value


def retained_dependencies(combined,*,run,fetch):
    """Deterministic proof bytes attributed to their actual services source."""
    for row in combined:
        if (row['domain'],row['partition'])!=('services','0') or row['k'] not in ('faa/indexer','faa/router'):
            continue
        record=S.FAA_RECORD_V2.decode(row['row'])
        if record['version']!=1:continue
        aggregates=[entry['row'] for entry in combined if (entry['domain'],entry['partition'],entry['k'])
            ==('services','0','aggregation/'+record['name']+'/1')]
        require(len(aggregates)==1,D.REFUSED_RECEIPT)
        aggregate=S.FAA_AGGREGATION_SET.decode(aggregates[0])
        proposal,guards=fetch(record['proposal_cid']),fetch(aggregate['dependencies'])
        require(type(proposal) is bytes and type(guards) is bytes,D.RETRY_UNAVAILABLE)
        raw=retention(record,proposal,guards,run=run)
        validate_retention(cbor.decode(raw),run=run,combined=combined)
        yield ids.cid(raw),raw


def original(combined,run,pending):
    L.work_policy(run)
    require(S.binding_of(pending)==S.binding_of(run) and pending['count']>0,D.REFUSED_BINDING)
    name=pending['name']
    subjects={s['participant_id'] for s in run['cpu_execution']['subjects']}
    admissions=[]
    for row in combined:
        if row['domain']!='services' or row['partition']!='0' or not row['k'].startswith('faa-admit/'+name+'/'):continue
        value=S.FAA_ADMISSION_V2.decode(row['row'])
        require(S.binding_of(value)==S.binding_of(run) and value['name']==name
            and value['contributor_pid'] in subjects and value['contributor_inc']==value['seq']==1
            and row['k']==S.rest('faa-admit',name,value['contributor_pid'],1,1),D.REFUSED_BINDING)
        admissions.append((row['k'],value))
    admissions.sort(key=lambda row:row[0])
    keys=[key for key,_ in admissions]
    raw=cbor.encode(keys)
    require(len(keys)==len(set(keys))==pending['count'] and 0<len(keys)<=len(subjects)
        and pending['entries_cid']==pending['source_cid']==ids.cid(raw)
        and pending['entries_digest']==ids.sha256(raw),D.REFUSED_RECEIPT)
    deps=S.dependency_vector_bytes(cbor.sorted_iarray([
        dict(cid=value['work_cid'],record='productive-work-evidence') for _,value in admissions],('cid',)))
    require(ids.cid(deps)==pending['dependencies'],D.REFUSED_RECEIPT)
    return raw,deps


def rows(combined):
    for row in combined:
        if row['domain']=='services' and row['partition']=='0' and row['k'] in ('faa-pending/indexer','faa-pending/router'):
            pending=S.FAA_PENDING_V2.decode(row['row'])
            require(row['k']=='faa-pending/'+pending['name'],D.REFUSED_BINDING)
            if pending['count']>0:yield pending


def export_dependencies(combined,*,run,add):
    by_cid={ids.cid(row['row']):row['row'] for row in combined}
    for pending in rows(combined):
        raw,deps=original(combined,run,pending)
        # Canonical preimages derive ONLY from these actual committed rows.
        # add() still checks their original CIDs; no new queue is written.
        add(pending['entries_cid'],KIND,raw)
        add(pending['dependencies'],'source-dependency-vector',deps)
        for dep in cbor.decode(deps):add(dep['cid'],dep['record'],by_cid.get(dep['cid']))


def validate_keys(value,*,run,combined):
    require(type(value) is list and type(combined) is list,D.RECORD_REJECTED)
    raw=cbor.encode(value)
    require(sum(original(combined,run,pending)[0]==raw for pending in rows(combined))==1,D.REFUSED_RECEIPT)


def validate_dependencies(combined,deps,fetch,*,run):
    declared={(dep['cid'],dep['record']) for dep in deps}
    for pending in rows(combined):
        raw,vector=original(combined,run,pending)
        require({(pending['entries_cid'],KIND),(pending['dependencies'],'source-dependency-vector')}
            <=declared,D.REFUSED_RECEIPT,'head omits original live FAA pending source')
        require(fetch(pending['entries_cid'])==raw and fetch(pending['dependencies'])==vector,D.REFUSED_DIGEST)
        require({(dep['cid'],dep['record']) for dep in cbor.decode(vector)}<=declared,D.REFUSED_RECEIPT)
