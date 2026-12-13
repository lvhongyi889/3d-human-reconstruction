"""Transfer only assigned source archives and verified results between the servers."""

import hashlib
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import time
import traceback

import paramiko


ROOT=Path(__file__).resolve().parent
REMOTE=PurePosixPath('/root/autodl-tmp/casdiffmvs_plan3_2k')
PILOT=ROOT.parent/'cas_plan3_pilot'
REMOTE_MODELS=REMOTE.parent/'cas_plan3_pilot'
WORKER_NAME=os.environ.get('PLAN3_BRIDGE_WORKER','worker2')
CONTROL=ROOT/('cluster_'+WORKER_NAME)
RESERVED_BYTES=7*2**30
CHUNK_BYTES=1024**2


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def ssh_client(control):
    ssh=paramiko.SSHClient()
    ssh.load_host_keys(str(control/'known_hosts'))
    ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
    return ssh


@contextmanager
def connect(secret):
    endpoint=CONTROL/'endpoint.json'
    address=read(endpoint)
    with ExitStack() as stack:
        stream=None
        if 'via' in address:
            gateway=CONTROL.parent/('cluster_'+address['via'])
            hop=read(gateway/'endpoint.json')
            jump=stack.enter_context(ssh_client(gateway))
            jump.connect(hop['host'],port=hop['port'],username='root',password=(gateway/'secret').read_text().strip(),
                         allow_agent=False,look_for_keys=False,timeout=16,banner_timeout=16,auth_timeout=16)
            jump.get_transport().set_keepalive(20)
            stream=jump.get_transport().open_channel('direct-tcpip',(address['host'],address['port']),
                                                     ('127.0.0.1',0),timeout=16)
            stack.callback(stream.close)
        ssh=stack.enter_context(ssh_client(CONTROL))
        ssh.connect(address['host'],port=address['port'],username='root',password=secret,sock=stream,
                    allow_agent=False,look_for_keys=False,timeout=16,banner_timeout=16,auth_timeout=16)
        ssh.get_transport().set_keepalive(20)
        yield ssh


def read_remote(sftp,path):
    try:
        with sftp.open(str(path),'rb') as file:
            return json.loads(file.read())
    except FileNotFoundError:
        return None


def write_remote(sftp,path,data):
    tmp=path.with_suffix('.tmp')
    with sftp.open(str(tmp),'wb') as file:
        file.write((json.dumps(data,allow_nan=False)+'\n').encode())
    sftp.posix_rename(str(tmp),str(path))


def remote_size(sftp,path):
    try:
        return sftp.stat(str(path)).st_size
    except FileNotFoundError:
        return -1


def send(ssh,sftp,local,target,expected):
    size=local.stat().st_size
    temp=target.with_suffix('.part')
    offset=max(0,remote_size(sftp,temp))
    if offset>size:
        sftp.remove(str(temp))
        offset=0
    print('BRIDGE_SEND',str(target),offset,size,flush=True)
    if offset<size:
        mode='r+b' if remote_size(sftp,temp)>=0 else 'wb'
        with local.open('rb') as source,sftp.open(str(temp),mode) as dest:
            source.seek(offset)
            dest.seek(offset)
            dest.set_pipelined(True)
            while chunk:=source.read(256*1024):
                dest.write(chunk)
    _,out,err=ssh.exec_command('sha256sum -- '+shlex.quote(str(temp)),timeout=90)
    values=out.read().decode().split()
    if out.channel.recv_exit_status()!=0 or not values:
        raise OSError(err.read().decode(errors='replace'))
    if values[0]!=expected or remote_size(sftp,temp)!=size:
        sftp.remove(str(temp))
        raise OSError(f'Hash mismatch uploading {local.name}; retrying this file')
    sftp.posix_rename(str(temp),str(target))


def receive(ssh,source,target,expected_size,expected_hash):
    if target.is_file():
        assert target.stat().st_size==expected_size and sha(target)==expected_hash
        return
    temp=target.with_suffix('.part')
    offset=temp.stat().st_size if temp.is_file() else 0
    if offset>expected_size:
        temp.unlink()
        offset=0
    if offset<expected_size:
        print('BRIDGE_RECEIVE',source.name,offset,expected_size,flush=True)
        _,out,err=ssh.exec_command(f'tail -c +{offset+1} -- {shlex.quote(str(source))}',timeout=45)
        try:
            with temp.open('ab') as file:
                while offset<expected_size:
                    data=out.read(min(CHUNK_BYTES,expected_size-offset))
                    if not data:
                        raise OSError(f'Incomplete remote archive: {source.name} at byte {offset}')
                    file.write(data)
                    offset+=len(data)
            if out.channel.recv_exit_status()!=0:
                raise OSError(err.read().decode(errors='replace'))
        finally:
            out.channel.close()
    if temp.stat().st_size!=expected_size or sha(temp)!=expected_hash:
        temp.unlink()
        raise OSError(f'Hash mismatch receiving {source.name}; retrying this file')
    temp.replace(target)


def deliver_assets(ssh,sftp):
    ready=REMOTE_MODELS/'models.ready'
    if read_remote(sftp,ready) is not None:
        return
    hashes={}
    names=['pose_landmarker.task','mask_models/u2net_human_seg.onnx']
    for name in names:
        local=PILOT/name
        hashes[name]=sha(local)
        send(ssh,sftp,local,REMOTE_MODELS/name,hashes[name])
    write_remote(sftp,ready,hashes)
    print('WORKER_MODEL_ASSETS_READY',flush=True)


def gather_results(ssh,sftp,assignments,accepted):
    names=sftp.listdir(str(REMOTE/'server_data/receipts'))
    for name in sorted(names):
        if not re.fullmatch(r'\d{4}\.json',name):
            continue
        scan=name[:-5]
        if scan in accepted:
            continue
        row=read_remote(sftp,REMOTE/'server_data/receipts'/name)
        assert assignments[scan]==row['role'] and row['scan']==scan
        ledger=ROOT/'index'/name
        if ledger.is_file():
            assert read(ledger)==row,scan
        if row['status']=='qualified':
            assert row['resolution_wh']==[1536,2048]
            packed=f"packs/{row['role']}/{scan}.zip"
            target=ROOT/'server_data'/packed
            partial=target.with_suffix('.part')
            remaining=row['bytes']-(partial.stat().st_size if partial.is_file() else 0)
            if not target.is_file() and shutil.disk_usage(target.parent).free<RESERVED_BYTES+max(remaining,0):
                return 'primary_disk_space_required'
            receive(ssh,REMOTE/'server_data'/packed,target,row['bytes'],row['sha256'])
            write(ledger,row)
            write_remote(sftp,REMOTE/'cluster_committed'/name,dict(sha256=row['sha256'],bytes=row['bytes']))
        else:
            write(ledger,row)
        accepted.add(scan)
        print(WORKER_NAME,'SCAN_COMMITTED',scan,row['status'],flush=True)
        return 'received_label'
    return 'idle'


def main():
    secret_path=CONTROL/'secret'
    assert not (secret_path.stat().st_mode & 0o077), 'Credential file must be owner-only'
    secret=secret_path.read_text().strip()
    routes=read(ROOT/'cluster_routes.json')
    manifest=read(ROOT/'splits/person_split_manifest.json')
    source={scan:(role,person['archive']) for role,value in manifest['splits'].items()
            for person in value['persons'] for scan in person['scans']}
    queue=read(ROOT/'server_code/render_queue.json')
    second=[row['scan'] for row in queue if routes[row['scan']]==WORKER_NAME]
    assignments={scan:source[scan][0] for scan in second}
    accepted=set()
    while True:
        try:
            with connect(secret) as ssh, ssh.open_sftp() as sftp:
                sftp.get_channel().settimeout(120)
                deliver_assets(ssh,sftp)
                while True:
                    stage=gather_results(ssh,sftp,assignments,accepted)
                    worker=read_remote(sftp,REMOTE/'server_flow_status.json')
                    write(CONTROL/'status_2k.json',dict(stage=stage,worker=worker,scans_committed=len(accepted),
                          assigned_scans=len(assignments),updated=time.time()))
                    if len(accepted)==len(assignments):
                        print(WORKER_NAME,'ASSIGNMENT_COMPLETE',len(accepted),flush=True)
                        return
                    if stage!='received_label':
                        time.sleep(12)
        except (OSError,EOFError,paramiko.SSHException) as error:
            traceback.print_exc()
            print(WORKER_NAME,'BRIDGE_RETRY',repr(error),flush=True)
            time.sleep(20)


if __name__=='__main__':
    main()
