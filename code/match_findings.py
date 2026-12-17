import re

import pandas as pd

from common import NLM, RESULTS, read_data_list
from readings import read_all

FINDINGS = {"cavity": r"(?<!thoracic )(?<!pleural )(?<!chest )cavit", "consolidation or infiltrate": r"consolidat|infiltrat|air ?space|(?<!nodular )opacit",
            "nodule": r"nodul", "miliary": r"miliary", "lymphadenopathy": r"lymph|adenopath|(?:hilar|mediastinal|enlarged)[a-z ]* nodes?\b",
            "fibrosis or scar": r"fibro|scar", "pleural effusion or thickening": r"pleur|effusion", "calcification": r"calcif|granuloma"}
NEGATED = r"\b(?:no|not|without|negative for|absence of|free of|clear of)\b(?! change).*?(?=[.;]|\bbut\b|\bwith\b|$)"


def mentions(text, pattern):
    return bool(re.search(pattern, re.sub(NEGATED, " ", str(text).lower())))


def flags(texts):
    return pd.DataFrame({name: [mentions(text, pattern) for text in texts] for name, pattern in FINDINGS.items()})


def main():
    data = read_data_list()
    images = data.loc[data.source.isin(NLM), ["filename", "label"]].reset_index(drop=True)
    texts = [reading["finding"] for reading in read_all(images.filename.str.rsplit(".", n=1).str[0])]
    table = pd.concat([images, flags(texts)], axis=1)
    table.to_csv(RESULTS / "findings.csv", index=False)
    print(table[table.label == "TB"].drop(columns=["filename", "label"]).sum().to_string())


if __name__ == "__main__":
    main()
