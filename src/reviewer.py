import json
import time
import requests
import random
from pathlib import Path
from src.config import (
    LLAMA_CPP_URL,
    LLAMA_CPP_MODEL,
    RESULTS_PROMPTS_DIR,
    RESULTS_GENERATED_DIR
)
from src.prompts import (
    SYSTEM_PROMPT_A,
    SYSTEM_PROMPT_B,
    SYSTEM_PROMPT_D,
    SYSTEM_PROMPT_C,
    USER_REVIEW_PROMPT,
    USER_META_REVIEW_PROMPT
)
from src.schemas import validate_and_clean_review

# Persistent HTTP session: reuses TCP connection to local server.
# Prevents connection objects from accumulating; response bodies are
# explicitly freed after each call so memory stays flat over 200 requests.
_SESSION = requests.Session()

def get_llm_response(system_prompt, user_prompt, try_json_format=True):
    """
    Queries the local llama.cpp OpenAI-compatible API.
    Returns (raw_content, token_info, duration_seconds, error).
    Uses a persistent Session to reuse TCP connections without accumulating
    response data in memory.
    """
    payload = {
        "model": LLAMA_CPP_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42
    }
    if try_json_format:
        payload["response_format"] = {"type": "json_object"}

    start_time = time.time()
    response = None
    try:
        response = _SESSION.post(LLAMA_CPP_URL, json=payload, timeout=180)
        duration = time.time() - start_time

        # If server rejects response_format, retry without it
        if response.status_code == 400 and try_json_format:
            response.close()
            response = None
            return get_llm_response(system_prompt, user_prompt, try_json_format=False)

        if response.status_code != 200:
            err_text = response.text
            response.close()
            return None, None, duration, f"HTTP Error {response.status_code}: {err_text}"

        data = response.json()
        # Immediately close response to release socket buffer memory
        response.close()
        response = None

        choice = data.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")

        # Free the full response dict — we only need content + usage
        usage = data.get("usage", {})
        token_info = {
            "tokens_prompt":    usage.get("prompt_tokens",    len(user_prompt.split()) * 4 // 3),
            "tokens_generated": usage.get("completion_tokens", len(content.split())    * 4 // 3)
        }
        del data

        return content, token_info, duration, None

    except requests.exceptions.Timeout:
        duration = time.time() - start_time
        return None, None, duration, (
            f"Local LLM server at {LLAMA_CPP_URL} is not responding "
            f"(timed out after 180 seconds)"
        )
    except Exception as e:
        duration = time.time() - start_time
        return None, None, duration, str(e)
    finally:
        # Guarantee socket buffer is released even on unexpected errors
        if response is not None:
            response.close()

def generate_mock_review(paper_title, paper_abstract, config_type):
    """Generates a synthetically correct review JSON that passes schema validation."""
    random.seed(hash(paper_title + config_type))
    
    # Establish scores depending on configuration
    if config_type == 'generic':
        rec = random.choice([3, 5, 6, 8])
        sound = random.randint(2, 4)
        clarity = random.randint(2, 4)
        significance = random.randint(2, 4)
        repro = random.choice([2, 3])
        conf = random.randint(3, 5)
    elif config_type == 'specialized':  # Reproducibility-focused
        rec = random.choice([1, 3, 5, 6])
        sound = random.randint(1, 3)
        clarity = random.randint(2, 4)
        significance = random.randint(2, 4)
        repro = random.choice([1, 2])  # lower reproducibility focus
        conf = random.randint(4, 5)  # higher confidence
    elif config_type == 'neutral':
        rec = random.choice([3, 5, 6, 8])
        sound = random.randint(2, 4)
        clarity = random.randint(2, 4)
        significance = random.randint(2, 4)
        repro = random.choice([2, 3])
        conf = random.randint(3, 4)
    else:  # meta-reviewer
        rec = random.choice([3, 5, 6, 8])
        sound = random.randint(2, 4)
        clarity = random.randint(2, 4)
        significance = random.randint(2, 4)
        repro = random.choice([2, 3])
        conf = random.randint(4, 5)
        
    ethics_present = "ethics" in paper_abstract.lower() or random.random() > 0.8
    ethics_quality = random.randint(1, 3) if ethics_present else None
    
    strengths = [
        f"The paper addresses a very relevant problem in machine learning concerning {paper_title[:30]}...",
        "The experiments are solid and show consistent improvements on the evaluated baselines.",
        "The writing is clear and easy to follow."
    ]
    
    # Highlight reproducibility in B
    if config_type == 'specialized':
        weaknesses = [
            "The method section lacks detail on parameter choices and initialization.",
            "Crucial hyperparameters are omitted, making reproducibility difficult.",
            "Statistical significance tests are missing from the primary result table."
        ]
    else:
        weaknesses = [
            "The baseline models evaluated are slightly outdated.",
            "The theoretical justification in Section 3 has some gaps.",
            "There are minor typos throughout the paper."
        ]
        
    questions = [
        "Can the authors clarify how hyperparameter tuning was conducted?",
        "How does the method scale to larger datasets?",
        "Have the authors considered comparing with the recent baseline X?"
    ]
    
    summary = f"Overall, this paper presents a study on {paper_title}. The proposed method is reasonable, but there are some concerns regarding {weaknesses[0].lower()} which need to be addressed."
    
    review_dict = {
        "Overall Recommendation": rec,
        "Confidence": conf,
        "Soundness": sound,
        "Clarity": clarity,
        "Significance": significance,
        "Reproducibility": repro,
        "Ethics Statement Present": ethics_present,
        "Ethics Statement Quality": ethics_quality,
        "Strengths": strengths,
        "Weaknesses": weaknesses,
        "Questions": questions,
        "Summary": summary
    }
    
    return review_dict

def run_configuration(paper, config_type, dry_run=False, review_a=None, review_b=None, review_d=None):
    """
    Executes a specific reviewer configuration for a paper.
    If dry_run is True, generates a mock review.
    """
    paper_id = paper["paper_id"]
    title = paper["title"]
    abstract = paper["abstract"]
    
    # 1. Determine prompts
    if config_type == 'generic':
        system_prompt = SYSTEM_PROMPT_A
        user_prompt = USER_REVIEW_PROMPT.format(title=title, abstract=abstract)
    elif config_type == 'specialized':
        system_prompt = SYSTEM_PROMPT_B
        user_prompt = USER_REVIEW_PROMPT.format(title=title, abstract=abstract)
    elif config_type == 'neutral':
        system_prompt = SYSTEM_PROMPT_D
        user_prompt = USER_REVIEW_PROMPT.format(title=title, abstract=abstract)
    elif config_type == 'meta':
        system_prompt = SYSTEM_PROMPT_C
        user_prompt = USER_META_REVIEW_PROMPT.format(
            title=title,
            abstract=abstract,
            review_a=json.dumps(review_a, indent=2),
            review_b=json.dumps(review_b, indent=2),
            review_d=json.dumps(review_d, indent=2)
        )
    else:
        raise ValueError(f"Unknown config_type: {config_type}")
        
    # Save the prompt used
    prompt_file = RESULTS_PROMPTS_DIR / f"{paper_id}_{config_type}.txt"
    with open(prompt_file, 'w', encoding='utf-8') as f:
        f.write(f"SYSTEM PROMPT:\n{system_prompt}\n\nUSER PROMPT:\n{user_prompt}")
        
    # 2. Get LLM response or generate mock
    if dry_run:
        # Mocking
        time.sleep(0.01)  # small sleep to mimic fast generation
        duration = 0.05
        review_dict = generate_mock_review(title, abstract, config_type)
        raw_output = json.dumps(review_dict, indent=2)
        token_info = {
            "tokens_prompt": len(user_prompt.split()) * 4 // 3,
            "tokens_generated": len(raw_output.split()) * 4 // 3
        }
        err = None
    else:
        # Querying live model with retries on validation fail
        retries = 3
        current_user_prompt = user_prompt
        raw_output = ""
        review_dict = None
        err = None
        token_info = {"tokens_prompt": 0, "tokens_generated": 0}
        duration = 0.0
        
        for attempt in range(1, retries + 1):
            raw_out, tokens, dur, error = get_llm_response(system_prompt, current_user_prompt)
            duration += dur
            if error:
                err = error
                print(f"[{paper_id} - {config_type}] Attempt {attempt} failed: {error}")
                time.sleep(2)
                continue
                
            raw_output = raw_out
            token_info["tokens_prompt"] += tokens.get("tokens_prompt", 0)
            token_info["tokens_generated"] += tokens.get("tokens_generated", 0)
            
            # Save raw output (overwrites each attempt to keep last)
            raw_file = RESULTS_GENERATED_DIR / f"{paper_id}_{config_type}_raw.txt"
            with open(raw_file, 'w', encoding='utf-8') as f:
                f.write(raw_output)
                
            # Validate
            cleaned, val_err = validate_and_clean_review(raw_output)
            if not val_err:
                review_dict = cleaned
                err = None
                break
            else:
                err = f"Validation Error: {val_err}"
                print(f"[{paper_id} - {config_type}] Attempt {attempt} validation failed: {val_err}")
                # Append error message to prompt for next attempt
                current_user_prompt = user_prompt + f"\n\nYour previous response failed validation with error: {val_err}. Please output a corrected JSON object conforming exactly to the requested schema."
                time.sleep(1)
                
        if not review_dict:
            # If all retries failed, fail execution to protect scientific integrity
            raise RuntimeError(f"All LLM generation and validation attempts failed for {paper_id} under configuration {config_type}. Error: {err}")
            
    # 3. Add metadata to review_dict
    review_dict["metadata"] = {
        "model": LLAMA_CPP_MODEL,
        "quantization": "Q4_K_M",
        "temperature": 0.0,
        "seed": 42,
        "context_length": 8192,
        "generation_time": round(duration, 2),
        "tokens_prompt": token_info["tokens_prompt"],
        "tokens_generated": token_info["tokens_generated"],
        "dry_run": dry_run,
        "error": err
    }
    
    # Save processed JSON
    json_file = RESULTS_GENERATED_DIR / f"{paper_id}_{config_type}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(review_dict, f, indent=2, ensure_ascii=False)
        
    return review_dict
