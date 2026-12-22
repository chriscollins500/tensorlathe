"""Check the actual local Pillow extension in the Windows language package."""

import base64
import csv
import hashlib
import sys
from pathlib import Path


def verify(root):
    binary = root / "PIL/_imagingmath.cp312-win_amd64.pyd"
    record = root / "pillow-13.0.0.dist-info/RECORD"
    if binary.resolve(strict=True) != binary or binary.stat().st_nlink != 1:
        raise ValueError("Expected private package file")
    data = binary.read_bytes()
    digest = hashlib.sha256(data)
    if digest.hexdigest() == "01c6f9de6f0d6ed46d1df1d4a9cdf47e399306870453f26a5326368f7db0b3ad":
        raise ValueError("Unpatched Pillow ImageMath in the distribution")
    expected = "sha256=" + base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=")
    with record.open(encoding="utf-8", newline="") as stream:
        manifest = [row[1:] for row in csv.reader(stream) if row[0] == binary.relative_to(root).as_posix()]
    if manifest != [[expected, str(len(data))]]:
        raise ValueError("ImageMath does not match the installed file manifest")
    sys.path.insert(0, str(root))
    from PIL import Image, ImageMath, _imagingmath

    if Path(_imagingmath.__file__).resolve() != binary:
        raise ValueError("Different Pillow installation")
    values = [-(2**31), -(2**31) + 1, -7, -1, 0, 1, 7, 2**31 - 1]
    divisors = [-3, -1, 0, 1, 3]
    pairs = [(a, b) for a in values for b in divisors]
    lhs = Image.new("I", (len(pairs), 1))
    rhs = Image.new("I", lhs.size)
    for i, (a, b) in enumerate(pairs):
        lhs.putpixel((i, 0), a)
        rhs.putpixel((i, 0), b)
    quotient = ImageMath.lambda_eval(lambda args: args["a"] / args["b"], a=lhs, b=rhs)
    remainder = ImageMath.lambda_eval(lambda args: args["a"] % args["b"], a=lhs, b=rhs)
    for i, (a, b) in enumerate(pairs):
        q = int(a / b) if b else 0
        r = a - q * b if b else 0
        if q == 2**31:
            q = -(2**31)
        actual = (quotient.getpixel((i, 0)), remainder.getpixel((i, 0)))
        if actual != (q, r):
            raise ArithmeticError((a, b, actual, q, r))
    print("Pillow ImageMath", digest.hexdigest(), len(pairs), "division and remainder pairs passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
