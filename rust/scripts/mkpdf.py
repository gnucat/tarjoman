"""Build a small multi-page PDF without any PDF library.

Used by the `tarjoman-app` book tests and by the screenshot fixture, so it stays
dependency-free on purpose: `reportlab`/`fpdf` are not workspace deps and the
script only needs to produce something MuPDF will actually parse.

The first version emitted a trailer with no cross-reference table. MuPDF
tolerates that for the catalog and page tree — the page count comes out right
— but silently drops the content streams, so every page rendered blank and
`plain_text()` was empty. The xref below is what makes the text real.

    python3 mkpdf.py <pages> <out.pdf>
"""

import sys


def build(count: int) -> bytes:
    # Object layout, in order of writing:
    #   3..  per page: page object, then its content stream
    #   last  the shared Helvetica font
    #   1     catalog, 2  pages tree — written after, offsets recorded
    font_obj = 3 + count * 2

    bodies = []  # (obj_number, payload)
    page_objs = []
    for p in range(count):
        stream = (
            "BT /F1 18 Tf 72 700 Td (Chapter %d: Introduction) Tj "
            "/F1 11 Tf 72 660 Td (This is page %d of a test book. The quick "
            "brown fox jumps over the lazy dog.) Tj ET" % (p, p)
        ).encode()
        page_obj, content_obj = 3 + p * 2, 4 + p * 2
        page_objs.append(page_obj)
        bodies.append(
            (
                page_obj,
                b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]"
                b"/Resources<</Font<</F1 %d 0 R>>>>/Contents %d 0 R>>"
                % (font_obj, content_obj),
            )
        )
        bodies.append(
            (content_obj, b"<</Length %d>>\nstream\n%s\nendstream" % (len(stream), stream))
        )
    bodies.append((font_obj, b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"))

    kids = b" ".join(b"%d 0 R" % n for n in page_objs)
    pages_dict = b"<</Type/Pages/Kids[%s]/Count %d>>" % (kids, count)

    out = bytearray(b"%PDF-1.4\n")
    pos = {}
    for number, payload in bodies:
        pos[number] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (number, payload)
    pos[1] = len(out)
    out += b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n"
    pos[2] = len(out)
    out += b"2 0 obj\n%s\nendobj\n" % pages_dict

    total = len(bodies) + 2
    out += b"xref\n0 %d\n" % (total + 1)
    out += b"0000000000 65535 f \n"
    for number in range(1, total + 1):
        out += b"%010d 00000 n \n" % pos[number]
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (
        total + 1,
        len(out),
    )
    return bytes(out)


def main() -> None:
    count = int(sys.argv[1])
    out = sys.argv[2]
    with open(out, "wb") as handle:
        handle.write(build(count))
    print(out)


if __name__ == "__main__":
    main()