#!/usr/bin/env python3
"""Make the secrets for the private login, and the authenticator QR code.

    python3 private/auth/setup.py            # asks for a password
    python3 private/auth/setup.py --generate # makes a random password and prints it once

Prints the Railway variables to set on the private-auth service (PRIVATE_PASSWORD_HASH,
PRIVATE_TOTP_SECRET, PRIVATE_SESSION_KEY) and the otpauth:// link for your authenticator
app. With `pip install qrcode`, also writes totp-qr.png next to this script (delete it after
scanning). Run it again to change the password; reuse the old TOTP secret with --keep-totp.
"""
import argparse
import base64
import getpass
import secrets
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import hash_password  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--generate", action="store_true", help="make a random password instead of asking")
parser.add_argument("--keep-totp", metavar="SECRET", help="keep this TOTP secret (only change the password)")
args = parser.parse_args()

if args.generate:
    password = "-".join(secrets.token_urlsafe(6) for _ in range(4))
else:
    password = getpass.getpass("New password (12+ characters): ")
    if len(password) < 12 or password != getpass.getpass("Again: "):
        sys.exit("Passwords differ or are shorter than 12 characters.")

totp_secret = args.keep_totp or base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")
uri = f"otpauth://totp/{quote('Learn from Data:private')}?secret={totp_secret}&issuer={quote('Learn from Data')}"

print("\nRailway variables for the private-auth service:\n")
print(f"PRIVATE_PASSWORD_HASH={hash_password(password)}")
print(f"PRIVATE_TOTP_SECRET={totp_secret}")
print(f"PRIVATE_SESSION_KEY={secrets.token_urlsafe(32)}")
if args.generate:
    print(f"\nPassword (shown once, store it in your password manager): {password}")
print(f"\nAuthenticator link: {uri}")
try:
    import qrcode

    out = Path(__file__).resolve().parent / "totp-qr.png"
    qrcode.make(uri).save(out)
    print(f"QR code: {out} (scan it, then delete it)")
except ImportError:
    print("(pip install qrcode to also get a QR image)")
