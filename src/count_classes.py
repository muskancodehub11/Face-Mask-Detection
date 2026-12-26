from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

ANNOTATION_DIR = Path("data/raw/kaggle/annotations")

counts = Counter()
xml_files = list(ANNOTATION_DIR.glob("*.xml"))

for xml_file in xml_files:
    root = ET.parse(xml_file).getroot()
    for obj in root.findall("object"):
        label = obj.find("name").text
        counts[label] += 1

print("Annotation files:", len(xml_files))
for label, number in counts.most_common():
    print(f"{label}: {number}")
print("Total faces:", sum(counts.values()))