"""Build small text PDFs by hand, so tests parse real files without fixtures on disk.

Run as a script to write a sample PDF, which the Docker check in CI uploads.
"""

from __future__ import annotations

import sys
from pathlib import Path


def make_pdf(pages: list[list[str]]) -> bytes:
    font_id = 3 + 2 * len(pages)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [{}] /Count {} >>".format(
            " ".join(f"{3 + 2 * index} 0 R" for index in range(len(pages))), len(pages)
        ),
    ]
    for index, lines in enumerate(pages):
        text = " ".join(f"({line}) Tj T*" for line in lines)
        stream = f"BT /F1 12 Tf 14 TL 72 720 Td {text} ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {4 + 2 * index} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    output = "%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    output += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return output.encode("latin-1")


FRUIT_PDF = make_pdf(
    [["Apples are red and grow on trees."], ["Bananas are yellow and grow in bunches."]]
)
EMPTY_PDF = make_pdf([[]])


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(FRUIT_PDF)
