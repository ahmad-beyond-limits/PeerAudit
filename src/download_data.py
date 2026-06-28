import json
import random
import re
import requests
import time
from pathlib import Path
from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR, setup_directories

def extract_score(field_dict, max_val):
    """Extracts rating score from OpenReview value string and normalizes it."""
    if not field_dict or 'value' not in field_dict:
        return None
    val_str = str(field_dict['value'])
    match = re.search(r'\d+', val_str)
    if match:
        raw_score = int(match.group())
        # Safeguard range
        raw_score = max(1, min(max_val, raw_score))
        return {
            "raw_score": raw_score,
            "scale_max": max_val,
            "normalized_score": round(raw_score / max_val, 4)
        }
    return None

def extract_text(field_dict):
    """Extracts text value from OpenReview field."""
    if not field_dict or 'value' not in field_dict:
        return ""
    return str(field_dict['value']).strip()

def download_openreview_data(limit_papers=200):
    """
    Downloads raw ICLR 2024 papers and reviews from OpenReview API v2.
    """
    print("Connecting to OpenReview API v2 (https://api2.openreview.net)...")
    base_url = "https://api2.openreview.net"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    submissions = []
    offset = 0
    chunk_size = 100
    
    # We want to retrieve enough papers to get a good pool with reviews
    while len(submissions) < limit_papers:
        params = {
            'invitation': 'ICLR.cc/2024/Conference/-/Submission',
            'details': 'directReplies',
            'limit': chunk_size,
            'offset': offset
        }
        try:
            response = requests.get(f"{base_url}/notes", params=params, headers=headers, timeout=30)
            if response.status_code == 429:
                print("Rate limited (429). Waiting 10 seconds...")
                time.sleep(10)
                continue
            if response.status_code != 200:
                print(f"Error fetching notes: Status code {response.status_code}")
                break
                
            data = response.json()
            notes = data.get('notes', [])
            if not notes:
                break
                
            submissions.extend(notes)
            print(f"Downloaded {len(submissions)} raw submissions...")
            offset += chunk_size
            time.sleep(1)
        except Exception as e:
            print(f"Network error: {e}")
            break
            
    return submissions

def generate_mock_data():
    """Generates synthetic peer review dataset for offline runs and testing."""
    print("Generating mock dataset for ICLR 2024...")
    random.seed(42)
    
    topics = ["Large Language Models", "Diffusion Models", "Reinforcement Learning", "Graph Neural Networks", "Contrastive Learning", "Optimization"]
    adjectives = ["Robust", "Scalable", "Efficient", "Unified", "Deceptive", "Implicit", "Theoretical"]
    nouns = ["Optimization", "Alignment", "Generalization", "Inference", "Architectures", "Representations"]
    
    raw_submissions = []
    
    for i in range(1, 101):  # Generate 100 mock submissions
        paper_id = f"mock_paper_{i:03d}"
        title = f"{random.choice(adjectives)} {random.choice(nouns)} for {random.choice(topics)}"
        abstract = f"In this work, we study the problem of {random.choice(topics).lower()}. We propose a novel approach that improves performance. Our empirical results show significant improvements on standard benchmarks."
        
        # Decision
        decision_val = "Accept (Poster)" if random.random() > 0.4 else "Reject"
        
        # Human reviews
        replies = []
        
        # Decision Reply
        replies.append({
            "id": f"dec_{paper_id}",
            "invitation": f"ICLR.cc/2024/Conference/Paper{i}/-/Decision",
            "content": {
                "decision": {"value": decision_val}
            }
        })
        
        # Review Replies
        num_reviews = random.randint(3, 4)
        for r_idx in range(1, num_reviews + 1):
            rating_val = random.choice([1, 3, 5, 6, 8, 10])
            # Align other scores slightly with rating
            soundness_val = max(1, min(4, int(rating_val / 2.5) + random.randint(-1, 1)))
            clarity_val = random.randint(2, 4)
            significance_val = max(1, min(4, int(rating_val / 2.5) + random.randint(-1, 1)))
            reproducibility_val = random.choice([1, 2, 3])
            confidence_val = random.randint(2, 5)
            
            # Ethics
            ethics_present = random.random() > 0.8
            ethics_quality = random.randint(1, 3) if ethics_present else None
            
            rev_text = f"The paper proposes an interesting method. The strengths include: good empirical results and clear writing. The weaknesses include: lack of theoretical justification and limited comparison. Overall, I recommend {rating_val}."
            
            replies.append({
                "id": f"rev_{paper_id}_{r_idx}",
                "invitation": f"ICLR.cc/2024/Conference/Paper{i}/-/Official_Review",
                "content": {
                    "rating": {"value": f"{rating_val}: standard description"},
                    "soundness": {"value": f"{soundness_val}: description"},
                    "clarity": {"value": f"{clarity_val}: description"},
                    "significance": {"value": f"{significance_val}: description"},
                    "reproducibility": {"value": f"{reproducibility_val}: description"},
                    "confidence": {"value": f"{confidence_val}: description"},
                    "review": {"value": rev_text},
                    "ethics_review": {"value": "Yes" if ethics_present else "No"},
                    "ethics_quality": {"value": f"{ethics_quality}" if ethics_present else None}
                }
            })
            
        raw_submissions.append({
            "id": paper_id,
            "content": {
                "title": {"value": title},
                "abstract": {"value": abstract}
            },
            "details": {
                "directReplies": replies
            }
        })
        
    return raw_submissions

def process_submissions(raw_submissions):
    """Filters, parses, and cleans paper and review data."""
    processed_papers = []
    
    for sub in raw_submissions:
        paper_id = sub.get("id")
        title = extract_text(sub.get("content", {}).get("title"))
        abstract = extract_text(sub.get("content", {}).get("abstract"))
        
        # Get decision and reviews
        decision = "Unknown"
        human_reviews = []
        
        replies = sub.get("details", {}).get("directReplies", [])
        for reply in replies:
            invitation = reply.get("invitation", "")
            
            if "Decision" in invitation:
                decision = extract_text(reply.get("content", {}).get("decision"))
            elif "Official_Review" in invitation:
                content = reply.get("content", {})
                
                rating = extract_score(content.get("rating"), 10)
                soundness = extract_score(content.get("soundness"), 4)
                clarity = extract_score(content.get("clarity"), 4)
                significance = extract_score(content.get("significance"), 4)
                reproducibility = extract_score(content.get("reproducibility"), 3)
                confidence = extract_score(content.get("confidence"), 5)
                
                review_text = extract_text(content.get("review"))
                if not review_text:
                    review_text = extract_text(content.get("main_review"))
                    
                # Handle Ethics
                ethics_present_str = extract_text(content.get("ethics_review"))
                ethics_present = ethics_present_str.lower() in ["yes", "true", "y"]
                ethics_quality = extract_score(content.get("ethics_quality"), 3)
                
                # If rating is extracted, we count it as a valid review
                if rating:
                    human_reviews.append({
                        "reviewer_id": reply.get("id"),
                        "rating": rating,
                        "soundness": soundness,
                        "clarity": clarity,
                        "significance": significance,
                        "reproducibility": reproducibility,
                        "confidence": confidence,
                        "ethics_present": ethics_present,
                        "ethics_quality": ethics_quality,
                        "review_text": review_text
                    })
                    
        # Add only if we have reviews
        if human_reviews:
            processed_papers.append({
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "decision": decision,
                "human_reviews": human_reviews,
                "llm_reviews": {}  # Placeholder for generated reviews
            })
            
    return processed_papers

def main(mock=False, limit_papers=200):
    setup_directories()
    
    raw_path = DATA_RAW_DIR / 'papers.json'
    raw_data = []
    if not mock:
        # If raw data already exists on disk, reuse it to avoid redundant API calls
        if raw_path.exists():
            print(f"[CACHE HIT] Found existing raw data at {raw_path}. Loading from disk...")
            with open(raw_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            print(f"Loaded {len(raw_data)} cached submissions from disk.")
        else:
            try:
                raw_data = download_openreview_data(limit_papers=limit_papers)
            except Exception as e:
                raise RuntimeError(f"Failed to fetch data from OpenReview API: {e}")
            if not raw_data:
                raise RuntimeError("Failed to retrieve any submissions from the OpenReview API. Disabling fallback to mock data on live runs.")
    else:
        raw_data = generate_mock_data()
        
    # Save raw data only if freshly downloaded or generated (not when loaded from cache)
    if not raw_path.exists() or mock:
        with open(raw_path, 'w', encoding='utf-8') as f:
            json.dump(raw_data, f, indent=2, ensure_ascii=False)
        print(f"Saved raw data ({len(raw_data)} records) to {raw_path}")
    else:
        print(f"Raw data already on disk ({len(raw_data)} records). Skipping re-save.")
    
    # Process data
    processed_papers = process_submissions(raw_data)
    print(f"Processed {len(processed_papers)} papers with valid human reviews.")
    
    if len(processed_papers) < 50:
        print(f"Warning: Only found {len(processed_papers)} papers. Scaling down sample requirement to match.")
        sample_size = len(processed_papers)
    else:
        sample_size = 50
        
    # Deterministic sampling
    processed_papers.sort(key=lambda p: p["paper_id"])
    random.seed(42)
    sampled_papers = random.sample(processed_papers, sample_size)
    sampled_ids = [p["paper_id"] for p in sampled_papers]
    
    # Save sampled ids
    sampled_ids_path = DATA_PROCESSED_DIR / 'sampled_ids.json'
    with open(sampled_ids_path, 'w', encoding='utf-8') as f:
        json.dump(sampled_ids, f, indent=2)
    print(f"Saved {sample_size} sampled paper IDs to {sampled_ids_path}")
    
    # Save processed papers
    processed_path = DATA_PROCESSED_DIR / 'papers.json'
    with open(processed_path, 'w', encoding='utf-8') as f:
        json.dump(sampled_papers, f, indent=2, ensure_ascii=False)
    print(f"Saved {sample_size} processed papers to {processed_path}")
    
    return sampled_papers

if __name__ == '__main__':
    import sys
    use_mock = '--mock' in sys.argv
    main(mock=use_mock)
