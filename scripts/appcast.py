#!/usr/bin/env python3
"""Add a release to the Sparkle appcast.

    scripts/appcast.py SITE_DIR --version 0.2.0 --build 12 --url URL \\
        --signature SIG --length BYTES [--min-os 14.0] [--notes-url URL]

SITE_DIR/releases.json is the source of truth (newest first); SITE_DIR/appcast.xml
is regenerated from it every time and never edited by hand. SIG and BYTES come
from Sparkle's `sign_update <file.dmg>`, which prints
`sparkle:edSignature="..." length="..."` using the EdDSA key in the keychain.
Adding a version that is already listed is an error.
"""
import argparse
import email.utils
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
ET.register_namespace("sparkle", SPARKLE)


def q(tag):
    return f"{{{SPARKLE}}}{tag}"


def render(releases):
    rss = ET.Element("rss", {"version": "2.0"})
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "Embershard"
    ET.SubElement(channel, "link").text = "https://tictacguy.github.io/Embershard/"
    ET.SubElement(channel, "description").text = "Embershard releases"
    ET.SubElement(channel, "language").text = "en"
    for r in releases:
        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = f"Embershard {r['version']}"
        ET.SubElement(item, "pubDate").text = r["date"]
        ET.SubElement(item, q("version")).text = r["build"]
        ET.SubElement(item, q("shortVersionString")).text = r["version"]
        ET.SubElement(item, q("minimumSystemVersion")).text = r["min_os"]
        if r.get("notes_url"):
            ET.SubElement(item, q("fullReleaseNotesLink")).text = r["notes_url"]
        ET.SubElement(item, "enclosure", {
            "url": r["url"],
            "length": str(r["length"]),
            "type": "application/octet-stream",
            q("edSignature"): r["signature"],
        })
    tree = ET.ElementTree(rss)
    ET.indent(tree, space="  ")
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path)
    ap.add_argument("--version", required=True, help="CFBundleShortVersionString, e.g. 0.2.0")
    ap.add_argument("--build", required=True, help="CFBundleVersion, e.g. 12")
    ap.add_argument("--url", required=True)
    ap.add_argument("--signature", required=True)
    ap.add_argument("--length", required=True, type=int)
    ap.add_argument("--min-os", default="14.0")
    ap.add_argument("--notes-url")
    a = ap.parse_args()

    db = a.site / "releases.json"
    releases = json.loads(db.read_text()) if db.exists() else []
    for r in releases:
        if r["build"] == a.build or r["version"] == a.version:
            sys.exit(f"{db}: version {a.version} (build {a.build}) is already listed")

    releases.insert(0, {
        "version": a.version, "build": a.build, "url": a.url,
        "signature": a.signature, "length": a.length, "min_os": a.min_os,
        "notes_url": a.notes_url, "date": email.utils.formatdate(usegmt=True),
    })
    db.write_text(json.dumps(releases, indent=2) + "\n")
    render(releases).write(a.site / "appcast.xml", encoding="utf-8", xml_declaration=True)
    print(f"{a.site}: added {a.version} (build {a.build}), {len(releases)} release(s) in the appcast")


if __name__ == "__main__":
    main()
