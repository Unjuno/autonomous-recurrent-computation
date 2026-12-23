import base64,hashlib,io,json,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
m=json.loads((p/'adaptive_archive_manifest.json').read_text())
enc=b''.join((p/name).read_bytes() for name in m['parts'])
data=base64.b64decode(enc)
assert hashlib.sha256(data).hexdigest()==m['zip_sha256']
with zipfile.ZipFile(io.BytesIO(data)) as z:
    assert sorted(z.namelist())==sorted(m['files'])
    for name in z.namelist():
        v=z.read(name)
        assert hashlib.sha256(v).hexdigest()==m['files'][name]
        (p/name).write_bytes(v)
print('Verified and extracted',len(m['files']),'files')
