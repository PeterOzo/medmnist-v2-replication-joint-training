# Downloads the 18 MedMNIST v2 files with aria2c and checks each against the MD5 recorded in the medmnist package.
import medmnist, os, subprocess, hashlib
from medmnist import INFO
flags = ['pathmnist','chestmnist','dermamnist','octmnist','pneumoniamnist','retinamnist','breastmnist','bloodmnist','tissuemnist','organamnist','organcmnist','organsmnist','organmnist3d','nodulemnist3d','adrenalmnist3d','fracturemnist3d','vesselmnist3d','synapsemnist3d']
root = os.path.expanduser('~/.medmnist'); os.makedirs(root, exist_ok=True)
with open('/workspace/dl.txt', 'w') as f:
    for k in flags:
        f.write(INFO[k]['url'] + '\n  out=' + k + '.npz\n')
subprocess.run(['aria2c', '-i', '/workspace/dl.txt', '-d', root, '-x', '8', '-s', '8', '-j', '6', '--allow-overwrite=true', '--auto-file-renaming=false', '--console-log-level=warn', '--summary-interval=30'])
bad = []
for k in flags:
    p = os.path.join(root, k + '.npz')
    ok = os.path.exists(p) and hashlib.md5(open(p, 'rb').read()).hexdigest() == INFO[k]['MD5']
    print(k, 'OK' if ok else 'BAD', os.path.getsize(p) if os.path.exists(p) else 0, flush=True)
    if not ok: bad.append(k)
print('ALL_DATA_OK' if not bad else 'DATA_BAD ' + ' '.join(bad))
