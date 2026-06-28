import json
from json_repair import repair_json

REQUIRED_KEYS = [
    "Overall Recommendation",
    "Confidence",
    "Soundness",
    "Clarity",
    "Significance",
    "Reproducibility",
    "Ethics Statement Present",
    "Ethics Statement Quality",
    "Strengths",
    "Weaknesses",
    "Questions",
    "Summary"
]

def validate_and_clean_review(json_str):
    """
    Parses, repairs, validates, and cleans the LLM review JSON.
    Returns (cleaned_dict, error_message). If successful, error_message is None.
    """
    try:
        # Attempt to repair the JSON if it is slightly malformed
        repaired = repair_json(json_str)
        data = json.loads(repaired)
    except Exception as e:
        return None, f"JSON parsing failed: {str(e)}"
    
    if not isinstance(data, dict):
        return None, "Root element of review must be a JSON object"
        
    errors = []
    cleaned = {}
    
    # 1. Check for required keys and do basic type conversions
    for key in REQUIRED_KEYS:
        if key not in data:
            errors.append(f"Missing required key: '{key}'")
            continue
            
        val = data[key]
        
        # Handle numerical keys
        if key in ["Overall Recommendation", "Confidence", "Soundness", "Clarity", "Significance", "Reproducibility"]:
            try:
                # If value is a string, extract digits or convert to float then int
                if isinstance(val, str):
                    # Try to extract the first number in the string
                    digits = "".join([c for c in val if c.isdigit() or c == '.'])
                    if digits:
                        val = int(float(digits))
                    else:
                        val = int(val)
                elif isinstance(val, (int, float)):
                    val = int(val)
                else:
                    errors.append(f"Key '{key}' must be an integer, got {type(val)}")
                    continue
                cleaned[key] = val
            except Exception:
                errors.append(f"Failed to convert key '{key}' value '{val}' to integer")
                
        # Handle Boolean key
        elif key == "Ethics Statement Present":
            if isinstance(val, str):
                cleaned[key] = val.lower() in ["true", "yes", "y", "1"]
            elif isinstance(val, bool):
                cleaned[key] = val
            elif isinstance(val, int):
                cleaned[key] = bool(val)
            else:
                errors.append(f"Key '{key}' must be a boolean, got {type(val)}")
                
        # Handle Ethics Statement Quality
        elif key == "Ethics Statement Quality":
            if val is None or val == "" or str(val).lower() == "null" or str(val).lower() == "none":
                cleaned[key] = None
            else:
                try:
                    if isinstance(val, str):
                        digits = "".join([c for c in val if c.isdigit() or c == '.'])
                        if digits:
                            val = int(float(digits))
                        else:
                            val = int(val)
                    cleaned[key] = int(val)
                except Exception:
                    errors.append(f"Failed to convert key '{key}' value '{val}' to integer or None")
                    
        # Handle lists of strings
        elif key in ["Strengths", "Weaknesses", "Questions"]:
            if not isinstance(val, list):
                if isinstance(val, str):
                    # Split by bullet points or newlines if it's a string
                    cleaned[key] = [item.strip("- *").strip() for item in val.split("\n") if item.strip()]
                else:
                    errors.append(f"Key '{key}' must be a list of strings")
            else:
                cleaned[key] = [str(item).strip() for item in val]
                
        # Handle Summary
        elif key == "Summary":
            cleaned[key] = str(val).strip()
            
    # 2. Check ranges and bounds for valid scores
    if not errors:
        # Check Overall Recommendation (1 to 10)
        rec = cleaned["Overall Recommendation"]
        if rec < 1 or rec > 10:
            errors.append(f"Overall Recommendation '{rec}' must be between 1 and 10")
            
        # Check Confidence (1 to 5)
        conf = cleaned["Confidence"]
        if conf < 1 or conf > 5:
            errors.append(f"Confidence '{conf}' must be between 1 and 5")
            
        # Check Soundness (1 to 4)
        sound = cleaned["Soundness"]
        if sound < 1 or sound > 4:
            errors.append(f"Soundness '{sound}' must be between 1 and 4")
            
        # Check Clarity (1 to 4)
        clar = cleaned["Clarity"]
        if clar < 1 or clar > 4:
            errors.append(f"Clarity '{clar}' must be between 1 and 4")
            
        # Check Significance (1 to 4)
        sig = cleaned["Significance"]
        if sig < 1 or sig > 4:
            errors.append(f"Significance '{sig}' must be between 1 and 4")
            
        # Check Reproducibility (1 to 3)
        repr_val = cleaned["Reproducibility"]
        if repr_val < 1 or repr_val > 3:
            errors.append(f"Reproducibility '{repr_val}' must be between 1 and 3")
            
        # Check Ethics Statement logic
        if cleaned["Ethics Statement Present"]:
            eq = cleaned["Ethics Statement Quality"]
            if eq is None:
                cleaned["Ethics Statement Quality"] = 2  # default if present but null
            elif eq < 1 or eq > 3:
                cleaned["Ethics Statement Quality"] = max(1, min(3, eq))
        else:
            cleaned["Ethics Statement Quality"] = None
            
    if errors:
        return None, "; ".join(errors)
    return cleaned, None
