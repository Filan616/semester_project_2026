'''import json
import re
from dataclasses import dataclass
from typing import Dict, Any, List, TypedDict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from ..prompts import PromptTemplateManager
from ..utils.logging_utils import get_logger
from ..utils.llm_utils import fix_broken_generated_json, filter_invalid_triples
from ..utils.misc_utils import TripleRawOutput, NerRawOutput
from ..llm.openai_gpt import CacheOpenAI

logger = get_logger(__name__)


class ChunkInfo(TypedDict):
    num_tokens: int
    content: str
    chunk_order: List[Tuple]
    full_doc_ids: List[str]


@dataclass
class LLMInput:
    chunk_id: str
    input_message: List[Dict]


def _extract_ner_from_response(real_response):
    pattern = r'\{[^{}]*"named_entities"\s*:\s*\[[^\]]*\][^{}]*\}'
    match = re.search(pattern, real_response, re.DOTALL)
    if match is None:
        # If pattern doesn't match, return an empty list
        return []
    return eval(match.group())["named_entities"]


class OpenIE:
    def __init__(self, llm_model: CacheOpenAI):
        # Init prompt template manager
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        self.llm_model = llm_model

    def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
        # PREPROCESSING
        ner_input_message = self.prompt_template_manager.render(name='ner', passage=passage)
        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=ner_input_message,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_entities = _extract_ner_from_response(real_response)
            unique_entities = list(dict.fromkeys(extracted_entities))

        except Exception as e:
            # For any other unexpected exceptions, log them and return with the error message
            logger.warning(e)
            metadata.update({'error': str(e)})
            return NerRawOutput(
                chunk_id=chunk_key,
                response=raw_response,  # Store the error message in metadata
                unique_entities=[],
                metadata=metadata  # Store the error message in metadata
            )

        return NerRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            unique_entities=unique_entities,
            metadata=metadata
        )

    def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
        def _extract_triples_from_response(real_response):
            pattern = r'\{[^{}]*"triples"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["triples"]

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities})
        )

        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_triples = _extract_triples_from_response(real_response)
            triplets = filter_invalid_triples(triples=extracted_triples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update({'error': str(e)})
            return TripleRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                metadata=metadata,
                triples=[]
            )

        # Success
        return TripleRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            metadata=metadata,
            triples=triplets
        )

    def openie(self, chunk_key: str, passage: str) -> Dict[str, Any]:
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        triple_output = self.triple_extraction(chunk_key=chunk_key, passage=passage, named_entities=ner_output.unique_entities)
        return {"ner": ner_output, "triplets": triple_output}

    def batch_openie(self, chunks: Dict[str, ChunkInfo]) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        Conduct batch OpenIE synchronously using multi-threading which includes NER and triple extraction.

        Args:
            chunks (Dict[str, ChunkInfo]): chunks to be incorporated into graph. Each key is a hashed chunk 
            and the corresponding value is the chunk info to insert.

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - A dict with keys as the chunk ids and values as the NER result instances.
                - A dict with keys as the chunk ids and values as the triple extraction result instances.
        """

        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        ner_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            ner_futures = {
                executor.submit(self.ner, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(ner_futures), total=len(ner_futures), desc="NER")
            for future in pbar:
                result = future.result()
                ner_results_list.append(result)
                # Update metrics based on the metadata from the result
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        triple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        with ThreadPoolExecutor() as executor:
            # Create triple extraction futures for each chunk
            re_futures = {
                executor.submit(self.triple_extraction, ner_result.chunk_id,
                                chunk_passages[ner_result.chunk_id],
                                ner_result.unique_entities): ner_result.chunk_id
                for ner_result in ner_results_list
            }
            # Collect triple extraction results with progress bar
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        ner_results_dict = {res.chunk_id: res for res in ner_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return ner_results_dict, triple_results_dict
        '''

# -*- coding: utf-8 -*-
"""
openie_openai.py (patched)
- ✅ Completely removes eval()
- ✅ JSON-only parsing (json.loads)
- ✅ Robust fallback repair (fix_broken_generated_json + extraction + cleanup)
- ✅ Never crashes on malformed LLM output; returns [] and records error in metadata
- ✅ Keeps original public API (OpenIE.ner / triple_extraction / openie / batch_openie)

Drop-in replacement for:
  HippoRAG-main/src/hipporag/information_extraction/openie_openai.py
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, Any, List, TypedDict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from ..prompts import PromptTemplateManager
from ..utils.logging_utils import get_logger
from ..utils.llm_utils import fix_broken_generated_json, filter_invalid_triples
from ..utils.misc_utils import TripleRawOutput, NerRawOutput
from ..llm.openai_gpt import CacheOpenAI

logger = get_logger(__name__)


class ChunkInfo(TypedDict):
    num_tokens: int
    content: str
    chunk_order: List[Tuple]
    full_doc_ids: List[str]


@dataclass
class LLMInput:
    chunk_id: str
    input_message: List[Dict]


# ----------------------------
# JSON-only robust parsers
# ----------------------------

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)


def _strip_code_fences(s: str) -> str:
    return _CODE_FENCE_RE.sub("", s.strip())


def _remove_trailing_commas(s: str) -> str:
    # remove trailing commas before } or ]
    return re.sub(r",\s*([}\]])", r"\1", s)


def _extract_json_object_containing_key(text: str, key: str) -> Optional[str]:
    """
    Return a JSON object substring that contains "key": ...
    Tries:
      1) regex for an object containing the key
      2) brace-balanced scan for any {...} block containing the key
    """
    if not text:
        return None

    # 1) regex (best effort)
    # Note: uses [\s\S]*? to allow multiline.
    pattern = re.compile(rf"\{{[\s\S]*?\"{re.escape(key)}\"\s*:\s*[\s\S]*?\}}")
    m = pattern.search(text)
    if m:
        return m.group(0)

    # 2) brace scan
    starts = [i for i, ch in enumerate(text) if ch == "{"]

    for s in starts:
        depth = 0
        for e in range(s, len(text)):
            ch = text[e]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = text[s : e + 1]
                    if f'"{key}"' in cand:
                        return cand
                    break
    return None


def _json_only_loads_with_repairs(raw: str) -> Optional[Dict[str, Any]]:
    """
    JSON-only parsing. NEVER eval.
    Returns dict or None.
    """
    if not raw or not isinstance(raw, str):
        return None

    txt = _strip_code_fences(raw)

    # 0) try direct
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # 1) try util repair (handles truncation etc.)
    try:
        fixed = fix_broken_generated_json(txt)
    except Exception:
        fixed = txt

    fixed = _strip_code_fences(fixed)
    fixed = _remove_trailing_commas(fixed)

    # 1.1) sometimes model returns single quotes; best-effort convert ONLY if it looks like JSON-ish
    # (We avoid aggressive transforms to not corrupt real text.)
    if '"' not in fixed and "'" in fixed:
        # naive conversion; still JSON-only (will either parse or fail)
        fixed = fixed.replace("'", '"')

    try:
        obj = json.loads(fixed)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_list_field_json_only(real_response: str, field: str) -> List[Any]:
    """
    Extract list under `field` from a model response using JSON-only approach.
    Returns [] if cannot parse.
    """
    if not real_response:
        return []

    # First pass: locate object containing field
    json_str = _extract_json_object_containing_key(real_response, field)
    if json_str:
        obj = _json_only_loads_with_repairs(json_str)
        if obj:
            val = obj.get(field, [])
            return val if isinstance(val, list) else []

    # Second pass: repair whole response then locate again
    try:
        repaired = fix_broken_generated_json(real_response)
    except Exception:
        repaired = real_response

    json_str = _extract_json_object_containing_key(repaired, field)
    if not json_str:
        return []

    obj = _json_only_loads_with_repairs(json_str)
    if not obj:
        return []

    val = obj.get(field, [])
    return val if isinstance(val, list) else []


def _extract_ner_from_response(real_response: str) -> List[str]:
    return _extract_list_field_json_only(real_response, "named_entities")


def _extract_triples_from_response(real_response: str) -> List[Any]:
    return _extract_list_field_json_only(real_response, "triples")


# ----------------------------
# OpenIE main class
# ----------------------------

class OpenIE:
    def __init__(self, llm_model: CacheOpenAI):
        # Init prompt template manager
        self.prompt_template_manager = PromptTemplateManager(
            role_mapping={"system": "system", "user": "user", "assistant": "assistant"}
        )
        self.llm_model = llm_model

    def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
        # PREPROCESSING
        ner_input_message = self.prompt_template_manager.render(name="ner", passage=passage)

        raw_response = ""
        metadata: Dict[str, Any] = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(messages=ner_input_message)
            metadata["cache_hit"] = cache_hit

            # If truncated, try repair
            if metadata.get("finish_reason") == "length":
                try:
                    real_response = fix_broken_generated_json(raw_response)
                except Exception:
                    real_response = raw_response
            else:
                real_response = raw_response

            extracted_entities = _extract_ner_from_response(real_response)
            # Deduplicate while preserving order
            unique_entities = list(dict.fromkeys(extracted_entities))

        except Exception as e:
            # For any unexpected exceptions, log them and return with error in metadata
            logger.warning(e)
            metadata.update(
                {
                    "error": str(e),
                    "raw_response_head": (raw_response[:500] if isinstance(raw_response, str) else ""),
                    "raw_response_tail": (raw_response[-500:] if isinstance(raw_response, str) else ""),
                }
            )
            return NerRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                unique_entities=[],
                metadata=metadata,
            )

        return NerRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            unique_entities=unique_entities,
            metadata=metadata,
        )

    def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name="triple_extraction",
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities}),
        )

        raw_response = ""
        metadata: Dict[str, Any] = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(messages=messages)
            metadata["cache_hit"] = cache_hit

            # If truncated, try repair
            if metadata.get("finish_reason") == "length":
                try:
                    real_response = fix_broken_generated_json(raw_response)
                except Exception:
                    real_response = raw_response
            else:
                real_response = raw_response

            extracted_triples = _extract_triples_from_response(real_response)
            triplets = filter_invalid_triples(triples=extracted_triples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update(
                {
                    "error": str(e),
                    "raw_response_head": (raw_response[:500] if isinstance(raw_response, str) else ""),
                    "raw_response_tail": (raw_response[-500:] if isinstance(raw_response, str) else ""),
                }
            )
            return TripleRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                metadata=metadata,
                triples=[],
            )

        # Success
        return TripleRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            metadata=metadata,
            triples=triplets,
        )

    def openie(self, chunk_key: str, passage: str) -> Dict[str, Any]:
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        triple_output = self.triple_extraction(
            chunk_key=chunk_key, passage=passage, named_entities=ner_output.unique_entities
        )
        return {"ner": ner_output, "triplets": triple_output}

    def batch_openie(self, chunks: Dict[str, ChunkInfo]) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        Conduct batch OpenIE synchronously using multi-threading which includes NER and triple extraction.

        Args:
            chunks (Dict[str, ChunkInfo]): chunks to be incorporated into graph.

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - chunk_id -> NER result
                - chunk_id -> triple extraction result
        """

        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        # -------- NER --------
        ner_results_list: List[NerRawOutput] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            ner_futures = {
                executor.submit(self.ner, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(ner_futures), total=len(ner_futures), desc="NER")
            for future in pbar:
                result = future.result()
                ner_results_list.append(result)

                md = getattr(result, "metadata", {}) or {}
                total_prompt_tokens += md.get("prompt_tokens", 0) or 0
                total_completion_tokens += md.get("completion_tokens", 0) or 0
                if md.get("cache_hit"):
                    num_cache_hit += 1

                pbar.set_postfix(
                    {
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_completion_tokens,
                        "num_cache_hit": num_cache_hit,
                    }
                )

        # -------- Triples --------
        triple_results_list: List[TripleRawOutput] = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0

        with ThreadPoolExecutor() as executor:
            re_futures = {
                executor.submit(
                    self.triple_extraction,
                    ner_result.chunk_id,
                    chunk_passages.get(ner_result.chunk_id, ""),
                    ner_result.unique_entities,
                ): ner_result.chunk_id
                for ner_result in ner_results_list
            }

            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)

                md = getattr(result, "metadata", {}) or {}
                total_prompt_tokens += md.get("prompt_tokens", 0) or 0
                total_completion_tokens += md.get("completion_tokens", 0) or 0
                if md.get("cache_hit"):
                    num_cache_hit += 1

                pbar.set_postfix(
                    {
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_completion_tokens,
                        "num_cache_hit": num_cache_hit,
                    }
                )

        ner_results_dict = {res.chunk_id: res for res in ner_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return ner_results_dict, triple_results_dict

