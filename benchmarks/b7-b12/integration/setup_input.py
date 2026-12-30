from pathlib import Path
import json,zipfile,hashlib
def stage(inputs,work,manifest):
    missing=set(manifest)
    def accept(name,size,get):
        for key in list(missing):
            if name.endswith(key) and size<128*1024**2:
                body=get()
                if hashlib.sha256(body).hexdigest()==manifest[key]:
                    p=work/key;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(body);missing.remove(key)
    archives=[]
    for p in inputs.rglob('*'):
        if p.is_file():
            if p.suffix.lower()=='.zip':archives.append(p)
            else:accept(p.as_posix(),p.stat().st_size,p.read_bytes)
        if not missing:break
    for p in archives:
        if not missing:break
        if not zipfile.is_zipfile(p):continue
        with zipfile.ZipFile(p) as z:
            for f in z.infolist():accept(f.filename,f.file_size,lambda:z.read(f))
    if missing:raise ValueError('Attach the private SOE141-results.zip from the completed pilot. Missing or changed: '+str(sorted(missing)))
    print('READY — all eight Office files match the v1.4.1 export')
