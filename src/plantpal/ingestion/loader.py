import os

from langchain_core.documents import Document

from plantpal.utils.config import config


def parse_front_matter(text):
    metadata = {}
    if not text.startswith("---"):
        return ({}, text)
    splits = text.split("---", maxsplit=2)
    header = splits[1]
    body = splits[2]

    for line in header.strip().splitlines():
        if ": " in line:
            pair = line.split(": ", maxsplit=1)
            attribute, value = pair[0], pair[1]
            metadata[attribute.strip()] = value.strip()
    return (metadata, body.strip())


def load_plants(folder=config["data"]["plants_folder"]):
    docs = []
    files = os.listdir(folder)
    for file in files:
        if not file.endswith(".md"):
            continue
        path = os.path.join(folder, file)
        text = open(path, encoding="utf-8").read()
        metadata, body = parse_front_matter(text)
        header = (
            f"{metadata['name']} (light: {metadata['light']}; toxicity: {metadata['toxicity']})"
        )
        docs.append(Document(page_content=f"{header}\n{body}", metadata=metadata))
    return docs
