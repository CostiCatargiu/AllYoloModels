"""Model catalog: expands families into model names and resolves a name into a full model spec."""
import copy
import re
from pathlib import Path

import yaml

from allyolo.config import PKG_DIR

_FMT_KEYS = ("name", "weights", "weights_url", "train_weights_url", "cfg", "hyp", "train_script")


class Catalog:
    def __init__(self, cfg=None):
        data = yaml.safe_load((PKG_DIR / "catalog.yaml").read_text())
        fams = data["families"]
        extra = (cfg.data.get("families") if cfg else None) or {}   # user additions / overrides in allyolo.yaml
        for k, v in extra.items():
            fams[k] = {**fams.get(k, {}), **v}
        self.families = fams
        self._index = {}
        for fam, f in fams.items():
            for size in f.get("sizes", [""]):
                spec = self._expand(fam, f, size)
                self._index[spec["name"].lower()] = spec
                for al in f.get("aliases", []):
                    self._index[al.replace("{size}", str(size)).lower()] = spec

    @staticmethod
    def _expand(fam, f, size):
        s = copy.deepcopy({k: v for k, v in f.items() if k not in ("sizes", "aliases", "size_overrides")})
        s.update(copy.deepcopy((f.get("size_overrides") or {}).get(size, {})))
        for k in _FMT_KEYS:
            if isinstance(s.get(k), str):
                s[k] = s[k].replace("{size}", str(size))
        if isinstance(s.get("extra_urls"), list):
            s["extra_urls"] = [u.replace("{size}", str(size)) for u in s["extra_urls"]]
        s["family"] = fam
        s["size"] = size
        s.setdefault("status", "ready")
        return s

    def names(self, family=None):
        seen, out = set(), []
        for fam, f in self.families.items():
            if family and fam != family:
                continue
            for size in f.get("sizes", [""]):
                n = f["name"].replace("{size}", str(size))
                if n not in seen:
                    seen.add(n)
                    out.append(n)
        return out

    def get(self, name):
        key = name.lower().strip()
        if key.endswith(".pt") or key.endswith(".yaml"):
            key = Path(key).stem
        if key in self._index:
            return self._index[key]
        # tolerant spellings: yolov12x -> yolo12x, yolov9c -> yolov9-c, yolo8n -> yolov8n
        alts = {re.sub(r"^yolov(1[1-9]|2\d)", r"yolo\1", key), re.sub(r"^yolo(5|6|7|8|9|10)", r"yolov\1", key),
                re.sub(r"^(yolov9|gelan)([tsmce])$", r"\1-\2", key)}
        for a in alts:
            if a in self._index:
                return self._index[a]
        return None

    def require(self, name):
        s = self.get(name)
        if s is None:
            close = [n for n in self.names() if n.startswith(re.sub(r"[^a-z]+.*$", "", name.lower())[:5])][:12]
            raise SystemExit(f"unknown model '{name}'. Try `allyolo models`." + (f" Similar: {', '.join(close)}" if close else ""))
        if s.get("status") == "planned":
            raise SystemExit(f"{s['title']} is not wired into AllYolo yet: {s.get('note', '')}")
        return s

    def guess_family_from_weights(self, path):
        """Best effort for a bare .pt: look at the file name."""
        s = self.get(Path(path).stem)
        return s
