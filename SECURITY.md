# Security

Report vulnerabilities through GitHub's private vulnerability reporting on this repository rather
than in a public issue.

## Handling of untrusted input

- **Checkpoints** load with `weights_only=True`, so a crafted pickle cannot run code. The one
  additional allowed type is `argparse.Namespace`, used by the original scripts.
- **facenet-pytorch weights** use a format that `weights_only=True` rejects. That check is switched
  off only while the detector is constructed from the files inside the installed package. Install
  the package from a source you trust.
- **Authenticator and feature files** load with `allow_pickle=False`.
- **Videos** are checked for extension, size and decodability. Output names are sanitised. Decoding
  still happens in OpenCV/FFmpeg: process videos from strangers in a sandbox and keep OpenCV updated.
- The scripts under `legacy/` have none of these protections. Do not run them on untrusted files.

Face crops are biometric data. Keep them out of Git (`.gitignore` covers the default folders) and
follow the terms of each dataset.
