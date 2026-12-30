"""Layout rules for the two verified Daguan workbooks in math_inbox."""
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache

CALC = "85089de58cdbcf656fa83fb684ea94639aa148aa760bb8d319743932ee27b906"
LINEAR = "53886135a35ca23af11d184f41b1265011a204b4a1c36f5949b176e5d764ca17"
CHAPTERS = {15: 896, 124: 684, 210: 645, 280: 451, 335: 396, 386: 248}
ALGEBRA = {7: "行列式", 23: "矩阵", 53: "向量", 70: "线性方程组",
           101: "特征值与特征向量", 127: "二次型", 151: "数学一专项"}


def lines(page):
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block["lines"]:
            spans = line["spans"]
            yield spans[0], "".join(s["text"] for s in spans).strip()


def split_y(page):
    # A matrix can extend well above a vertically centered question number.
    import numpy as np
    import pymupdf
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY)
    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    blank = (pixels[:, 44:550] > 244).all(axis=1)
    gaps = np.flatnonzero(blank[:-2] & blank[1:-1] & blank[2:]) + 1

    def before(y):
        prior = gaps[(gaps <= y) & (gaps >= max(39, y-65))]
        return float(prior[-1]) if len(prior) else y-3
    return before


def markers(doc, linear):
    chapter = None
    sections = {}
    counts = Counter()
    if not linear:
        for depth, title, page in doc.get_toc():
            if depth == 1:
                chapter = page
            if depth in (2, 3) and " " in title:
                number, name = title.split(" ", 1)
                sections[chapter, number] = name
    start, stop = (7, 155) if linear else (15, 415)
    for n in range(start, stop + 1):
        if n in (ALGEBRA if linear else CHAPTERS):
            chapter = n
        events = []
        if linear:
            boundary = split_y(doc[n-1])
        for s, text in lines(doc[n-1]):
            x, y = s["bbox"][:2]
            if linear:
                if abs(x-72) > 1 or s["font"] != "SimSun" or text == "5.极大无关组":
                    continue
                if n == 9 and text.startswith("4. n 阶行列式"):
                    continue
                match = re.match(r"^(\d+[.．、]|\(4\)(?=900)|\(3\)(?=25 张宇))", text)
                tag = "线代·" + ALGEBRA[chapter]
            else:
                if s["color"] != 1462379:
                    continue
                match = re.match(r"^(\d[\d.]*-\d{3})", text)
                if match:
                    parts = match[1].split("-")[0].split(".")
                    tag = sections.get((chapter, ".".join(parts[:2])), sections.get((chapter, parts[0]), "综合"))
                    prefix = {124:"一元微分", 210:"积分", 280:"微分方程", 335:"多元微分"}.get(chapter)
                    if prefix:
                        tag = prefix + "·" + tag
                    if chapter == 386:
                        tag = "二重积分·" + tag
            if match:
                counts[chapter] += 1
                events.append((boundary(y) if linear else round(y-3, 1), x, match[1], tag))
        for y, x, code, tag in sorted(events, key=lambda e: e[0] + (20 if e[1] > 300 else 0)):
            yield n, y, x, code, tag
    if not linear and counts != Counter(CHAPTERS):
        raise ValueError("章节数量异常")
    if linear and sum(counts.values()) != 955:
        raise ValueError("线代题数异常")


def extract(doc, linear):
    events = list(markers(doc, linear))
    @lru_cache(maxsize=3)
    def textpage(num):
        return [(s["bbox"][0], s["bbox"][1]+4, text) for s, text in lines(doc[num-1])]

    bottom = 803 if linear else 787
    for i, (n, y, x, code, tag) in enumerate(events):
        j = i + 1
        left, right = 42, 552
        if not linear and x > 300:
            left = 300
        elif not linear and 56 < x < 60:
            right = 300
            j += 1
        if j < len(events):
            end, top = events[j][:2]
        else:
            end, top = n, bottom
        clips, texts = [], []
        for num in range(n, end + 1):
            if num != n and num in (ALGEBRA if linear else CHAPTERS):
                break
            a = y if num == n else 39 if linear else 49
            b = top if num == end else bottom
            if b <= a:
                continue
            rect = (left, a, right, b)
            body = " ".join(t for sx, sy, t in textpage(num) if left <= sx < right and a <= sy < b).strip()
            if num != n and not body:
                continue
            clips.append((num, *rect))
            texts.append(body)
        if not clips or code not in texts[0]:
            raise ValueError(f"题号异常 {n} {code}")
        text = re.sub(r"[\x00-\x1f\ue000-\uf8ff]+", " ", " ".join(texts))
        if linear and n == 97 and code == "14.":
            # Printed question 15 starts on the last line of 14.
            for regions in ([(97, 42, y, 552, 576), (97, 42, 576, 311, 630)],
                            [(97, 311, 576, 552, 630), (97, 42, 630, 552, top)]):
                body = " ".join(doc[96].get_text(clip=r).strip() for _, *r in regions)
                yield tag, regions, f"{tag} · {body}"
        else:
            yield tag, clips, f"{tag} · {text}"


def load_book(db, path, source, digest):
    import pymupdf
    expected = 956 if digest == LINEAR else sum(CHAPTERS.values())
    if db.execute("SELECT COUNT(*) FROM crops JOIN questions ON qid=id WHERE digest=? AND source=?",
                  (digest, source)).fetchone()[0] == expected:
        return expected, 0
    with pymupdf.open(path) as doc, db:
        found = added = 0
        for tag, clips, stem in extract(doc, digest == LINEAR):
            found += 1
            key = hashlib.sha256(f"{digest}:{found}".encode()).hexdigest()
            added += db.execute("INSERT OR IGNORE INTO questions VALUES(?,?,?,?,?,?)",
                                (key, stem, "", tag, source, clips[0][0])).rowcount
            db.execute("INSERT OR IGNORE INTO crops VALUES(?,?,?)", (key, digest, json.dumps(clips)))
        if found != expected:
            raise ValueError("拆题数量异常")
        if added:
            db.execute("UPDATE bank_version SET rev=rev+1 WHERE id=1")
    return found, added


@lru_cache(maxsize=3)
def verified(path, stamp, digest):
    return hashlib.sha256(path.read_bytes()).hexdigest() == digest


def pictures(row, root):
    if not row.get("clips"):
        return []
    import pymupdf
    path = (root / row["source"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return []
    if not verified(path, path.stat().st_mtime_ns, row["digest"]):
        return []
    with pymupdf.open(path) as doc:
        return [doc[num-1].get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect).tobytes("png")
                for num, *rect in json.loads(row["clips"])]
