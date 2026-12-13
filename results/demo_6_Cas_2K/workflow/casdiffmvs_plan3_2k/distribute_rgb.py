"""Feed native 2K RGB tickets to the configured Linux workers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from zipfile import ZipFile, ZIP_STORED

import paramiko

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent
REMOTE='/root/autodl-tmp/casdiffmvs_plan3_2k'
TEXTURE=Path('E:/图像转3D/数据集/texture_3')
NAMES={f'view_{index:03d}.png' for index in range(36)}
CAPACITY=8


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def connect(entry):
    client=paramiko.SSHClient()
    client.load_system_host_keys()
    if entry.get('known_hosts'):
        client.load_host_keys(entry['known_hosts'])
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(entry['host'],port=entry['port'],username='root',password=entry['password'],
                   allow_agent=False,look_for_keys=False,timeout=15,banner_timeout=15,auth_timeout=15)
    client.get_transport().set_keepalive(20)
    return client


def read_nodes(path):
    if path.suffix!='.dpapi':
        return read(path)
    script="$key=(Get-Content -LiteralPath '"+str(path.resolve()).replace("'","''")+"' -Raw).Trim() | ConvertTo-SecureString; [Console]::Write([Net.NetworkCredential]::new('', $key).Password)"
    return json.loads(subprocess.check_output(['pwsh.exe','-NoProfile','-NonInteractive','-Command',script],
                        text=True,creationflags=subprocess.CREATE_NO_WINDOW))


def upload_rgb(ssh,sftp,item,receipt):
    scan=item['scan']
    hashes=receipt['rgb_sha256']
    assert (receipt['scan'],receipt['split'],receipt['wh'])==(scan,item['role'],[1536,2048])
    assert set(hashes)==NAMES
    remote=f'{REMOTE}/inbox/{scan}.zip'
    temporary=remote+'.part'
    with tempfile.TemporaryDirectory(prefix='casdiff_2k_') as scratch:
        local=Path(scratch)/f'{scan}.zip'
        with ZipFile(local,'w',ZIP_STORED) as images:
            for name in sorted(NAMES):
                path=TEXTURE/scan/name
                assert digest(path)==hashes[name],path
                images.write(path,name)
        size=local.stat().st_size
        sha=digest(local)
        sftp.put(str(local),temporary,confirm=True)
        _,output,error=ssh.exec_command(f'sha256sum -- {temporary}',timeout=45)
        answer=output.read().decode().split()
        if output.channel.recv_exit_status()!=0 or not answer:
            raise OSError(error.read().decode())
        if answer[0]!=sha:
            raise OSError(f'Uploaded RGB package checksum mismatch: {scan}')
        sftp.posix_rename(temporary,remote)
    marker=f'{REMOTE}/ready/{scan}.json'
    with sftp.open(marker+'.tmp','wb') as stream:
        item=dict(item,bytes=size,sha256=sha,rgb_sha256=hashes,resolution_wh=[1536,2048],source='texture_3')
        stream.write((json.dumps(item,allow_nan=False)+'\n').encode())
    sftp.posix_rename(marker+'.tmp',marker)
    print('2K_RGB_QUEUED',scan,item['role'],size,flush=True)


def dispatch(node,entry,items):
    while True:
        try:
            with connect(entry) as ssh, ssh.open_sftp() as sftp:
                sftp.get_channel().settimeout(120)
                while True:
                    ready={Path(name).stem for name in sftp.listdir(f'{REMOTE}/ready') if re.fullmatch(r'\d{4}\.json',name)}
                    labeled={Path(name).stem for name in sftp.listdir(f'{REMOTE}/index') if re.fullmatch(r'\d{4}\.json',name)}
                    pending=[row for row in items if row['scan'] not in ready|labeled]
                    if not pending:
                        print('2K_WORKER_INPUTS_COMPLETE',node,len(items),flush=True)
                        return
                    capacity=CAPACITY if labeled else 2
                    slots=max(capacity-len(ready-labeled),0)
                    for row in pending:
                        if not slots:
                            break
                        scan=row['scan']
                        file=PLAN/'render_receipts_2k'/f'{scan}.json'
                        if file.is_file() and (TEXTURE/scan).is_dir():
                            upload_rgb(ssh,sftp,row,read(file))
                            slots-=1
                    time.sleep(10)
        except (OSError,EOFError,paramiko.SSHException) as error:
            print('2K_CONNECTION_RETRY',node,type(error).__name__,flush=True)
            time.sleep(20)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nodes',type=Path,help='Protected connection JSON keyed by server role')
    parser.add_argument('--routes',type=Path,default=PLAN/'cluster_routes.json')
    args=parser.parse_args()
    nodes=read_nodes(args.nodes)
    routes=read(args.routes)
    queue=read(PLAN/'render_queue.json')
    assert len(routes)==len(queue)==811 and set(routes.values())==set(nodes)
    assert set(routes)=={row['scan'] for row in queue}
    with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
        work=[executor.submit(dispatch,name,entry,[row for row in queue if routes[row['scan']]==name])
              for name,entry in nodes.items()]
        for result in work:
            result.result()


if __name__=='__main__':
    main()
