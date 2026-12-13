# CNN weights

Download the three files from the
[v1.0.0 release](https://github.com/LeonXiao68/orbital-habitat-mil/releases/tag/v1.0.0) into this folder:

| File | Size | SHA-256 |
|---|---|---|
| `resnet50_2p5d_locked.pth` | 94.3 MB | `683341e79798ed707b153019cbbe7665cf83f48f08a2d93c9b08e8df38c39b9c` |
| `densenet201_2p5d_locked.pth` | 73.7 MB | `c85eb72c27447eff77071eccc7f7e9bce5293f86b14b7f68c1cc3297a9f26e14` |
| `vgg19_2p5d_locked.pth` | 558.3 MB | `d6bc3b8b22bf9fd0a1e8191ef482d844984df07233186b596cc08fc1065e3a9c` |

Check them with `sha256sum -c SHA256SUMS.txt` (Linux), `shasum -a 256 -c SHA256SUMS.txt` (macOS)
or `Get-FileHash <file> -Algorithm SHA256` (Windows PowerShell). `run_inference.py` also verifies
the checksums before loading the weights. The `.pth` files are git-ignored.
