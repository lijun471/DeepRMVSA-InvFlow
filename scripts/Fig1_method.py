"""Export the manuscript vector schematic and render its PNG preview."""
from pathlib import Path
import pymupdf
from figure_style import parser, EXPORT


def main():
    args = parser(__doc__, EXPORT["schematic_dpi"]).parse_args()
    source = Path(__file__).resolve().parents[1] / "assets" / "Fig1_method.pdf"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf = args.output_dir / source.name
    png = pdf.with_suffix(".png")
    if pdf.exists() or png.exists():
        raise FileExistsError("Choose a fresh output location.")
    if args.dpi <= 0:
        raise ValueError("Use a positive resolution.")
    with pymupdf.open(source) as doc:
        zoom = args.dpi / 72
        data = doc[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    for target, content in [(pdf, source.read_bytes()), (png, data)]:
        with target.open("xb") as out:
            out.write(content)
        print("Wrote", target)


if __name__ == "__main__":
    main()
