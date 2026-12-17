"""Lossless replay of an image prefix already held by the local episode store."""

from __future__ import annotations

import hashlib


def image_digest(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()


class PrefixClient:
    """Send the original messages with previously accepted images represented by digest.

    One instance per episode. Only compact the prefix of a *successful* request. In
    particular, a new observation identical to an earlier one is still a new image.
    The server checks the same message fingerprints as for uncompressed requests.
    """

    def __init__(self, inner):
        self.inner = inner
        self.sent = 0
        self.digests = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _compact(self, part):
        if not isinstance(part, dict) or part.get("type") != "image_url":
            return part
        url = part["image_url"]["url"]
        if url not in self.digests:
            self.digests[url] = image_digest(url)
        return {"type": "image_url", "mrrobo_prefix_sha": self.digests[url]}

    def complete(self, messages, *args, **kwargs):
        outgoing = []
        for index, msg in enumerate(messages):
            if index < self.sent and isinstance(msg.get("content"), list):
                msg = {**msg, "content": [self._compact(p) for p in msg["content"]]}
            outgoing.append(msg)
        result = self.inner.complete(outgoing, *args, **kwargs)
        self.sent = len(messages)
        return result
