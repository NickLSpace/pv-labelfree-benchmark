"""pv_png_only: .pdf/.svg targets are skipped, .png is written, disable() restores savefig.

Run:  python tests/png_only_test.py
"""
import os
import tempfile

import _new_common  # noqa: F401
import matplotlib.pyplot as plt
import pv_png_only as png


def main():
    d = tempfile.mkdtemp()
    open(os.path.join(d, "old.pdf"), "w").write("x")
    png.enable()
    fig = plt.figure(); plt.plot([0, 1])
    fig.savefig(os.path.join(d, "a.png")); fig.savefig(os.path.join(d, "a.pdf")); plt.savefig(os.path.join(d, "b.svg"))
    assert os.path.exists(os.path.join(d, "a.png"))
    assert not os.path.exists(os.path.join(d, "a.pdf")) and not os.path.exists(os.path.join(d, "b.svg"))
    assert png.remove_existing_pdfs(d) == 1 and not os.path.exists(os.path.join(d, "old.pdf"))
    png.disable()
    fig.savefig(os.path.join(d, "c.pdf"))
    assert os.path.exists(os.path.join(d, "c.pdf"))
    print("png_only_test OK")


if __name__ == "__main__":
    main()
