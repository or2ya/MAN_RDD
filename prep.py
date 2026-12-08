import random
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# Settings

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rdd_full"
CLASSES = ["D00", "D10", "D20", "D40"]       # Defects
VAL_SHARE = 0.2                              # Validation to train ratio
random.seed(42)                              # Generator seed (for identical results)

imgs, inst, unknown, skipped = Counter(), Counter(), Counter(), Counter()



def list_names(archive):
    try:
        with zipfile.ZipFile(archive) as z:
            return z.namelist()
    except zipfile.BadZipFile:
        r = subprocess.run(["tar", "-tf", str(archive)], capture_output=True, text=True, check=True)
        return r.stdout.splitlines()


def extract_member(archive, member, dst):
    """Extracts one file from the archive."""
    try:
        with zipfile.ZipFile(archive) as z:
            z.extract(member, dst)
    except zipfile.BadZipFile:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(dst), member], check=True)


def extract_all(archive, dst):
    """Extracts all files from the archive."""
    try:
        with zipfile.ZipFile(archive) as z:
            z.extractall(dst)
    except zipfile.BadZipFile:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(dst)], check=True)


# XML to YOLO txt
def xml_to_yolo(xml_path):
    """Returns a list of YOLO annotation strings or None if the file is corrupted."""
    try:
        root = ET.parse(xml_path).getroot()
        w = int(root.find("size/width").text)
        h = int(root.find("size/height").text)
    except (ET.ParseError, AttributeError, ValueError, TypeError):
        return None
    if w <= 0 or h <= 0:
        return None

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            unknown[name] += 1
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, x1), min(w, x2)          # Reshaping
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        # YOLO: class, center x, center y, width, height (all from 0 to 1)
        lines.append(f"{CLASSES.index(name)} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} "
                     f"{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return lines


# Country processing
def process_country(country, root, want_test):
    # 1. Collecting pairs (photo, annotation) from train
    samples = []
    for xml in root.rglob("*.xml"):
        if "train" not in xml.relative_to(root).parts:
            continue
        img = xml.parents[2] / "images" / (xml.stem + ".jpg")   # train/annotations/xmls -> train/images
        if not img.exists():
            skipped[country + ": no photo"] += 1
            continue
        lines = xml_to_yolo(xml)
        if lines is None:
            skipped[country + ": damaged xml"] += 1
            continue
        samples.append((img, lines))

    # 2. Divide into train/val within the country
    random.shuffle(samples)
    n_val = int(len(samples) * VAL_SHARE)
    for i, (img, lines) in enumerate(samples):
        split = "val" if i < n_val else "train"
        name = f"{country}_{img.name}"                 # Country prefix to avoid name conflicts
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.move(str(img), OUT / "images" / split / name)
        (OUT / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines))
        imgs[split] += 1
        for line in lines:
            inst[(split, CLASSES[int(line.split()[0])])] += 1

    # 3. Test (w/o annotation)
    if want_test:
        test_files = [p for p in root.rglob("*.jpg") if "test" in p.relative_to(root).parts]
        (OUT / "test_images").mkdir(parents=True, exist_ok=True)
        for p in test_files:
            shutil.move(str(p), OUT / "test_images" / f"{country}_{p.name}")
        imgs["test"] += len(test_files)

def collect(archive):
    archive = Path(archive)
    want_test = input("Combine test pictures? (y/n): ").strip().lower() == "y"

    if OUT.exists():
        sys.exit(f"Directory {OUT} exists. Delete or change OUT.")
    if not archive.exists():
        sys.exit(f"Archive not found: {archive}")

    names = list_names(archive)
    country_zips = sorted(n for n in names if n.lower().endswith(".zip"))
    if not country_zips:
        print("No zip files found inside the archive.")
        print("\n".join(names[:30]))
        sys.exit("Structure not supported.")

    tmp = OUT / "_tmp"
    for z in country_zips:
        country = Path(z).stem
        print(f"Working on {country}...")
        tmp.mkdir(parents=True, exist_ok=True)
        extract_member(archive, z, tmp)            # Extract country's zip
        inner = tmp / z
        cdir = tmp / "unpacked"
        cdir.mkdir()
        extract_all(inner, cdir)                   # Extract country's files
        inner.unlink()                             # Zip no longer needed
        process_country(country, cdir, want_test)
        shutil.rmtree(tmp)                         # Clean up

    # data.yaml for YOLO
    yaml = (f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (OUT / "data.yaml").write_text(yaml)

    # Conclusion
    print("\nPhoto:", dict(imgs))
    print("Defects (split, class):")
    for k in sorted(inst):
        print(" ", k, inst[k])
    if unknown:
        print("Unknown classes (skipped):", dict(unknown))
    if skipped:
        print("Skipped:", dict(skipped))


if __name__ == "__main__":
    collect(sys.argv[1] if len(sys.argv) > 1 else "RDD2022_released_through_CRDDC2022.zip")