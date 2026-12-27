"""The native path: Inspect's own OpenAI-compatible model interface, sending each tool schema whole.

Inspect's class takes six keywords out of every schema before it sends it (`pattern`, `minLength`, `maxLength`,
`minimum`, `maximum`, `examples`), because some hosted services refuse them, and says that a subclass may keep them.
llama-server reads them, the text path has always sent them, and the large catalogue (`cat72.py`) is there to ask a
server and a model about them. Nothing else differs: a case whose schemas use none of the six, as no family's own
do, is sent the same bytes as by Inspect's class.
"""

from __future__ import annotations

from inspect_ai.model import modelapi
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI


@modelapi(name="nite-native")
class NativePathAPI(OpenAICompatibleAPI):
    @property
    def schema_exclude_fields(self) -> set[str] | None:
        return None
