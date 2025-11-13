

import argparse
import datetime
import json
import os
import re
from typing import List, Dict
from typing_extensions import TypedDict

import google.generativeai as genai
from langgraph.graph import StateGraph, END

# --- State Definition ---
class AgentState(TypedDict, total=False):
    topic: str
    voice_file: str
    week_plan: List[Dict]
    drafts: List[Dict]
    revised_posts: Dict

# --- Environment and API Key ---
def check_api_key():
    """Check for Google API Key and configure the generative AI model."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        exit(1)
    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-1.5-pro')

# --- Utility Functions ---
def load_voice_profile(file_path: str) -> Dict:
    """Load the voice profile from a JSON file."""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Voice profile file not found at {file_path}")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {file_path}")
        exit(1)

def clean_json_response(text: str) -> Dict:
    """Clean and parse a JSON response from a string, removing code fences."""
    # Remove markdown code fences
    text = re.sub(r'```(json)?', '', text)
    text = re.sub(r'```', '', text)
    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"JSON Decode Error: {e}")
        print(f"Problematic text: {text}")
        return None

# --- Graph Nodes ---
def plan_node(state: AgentState) -> AgentState:
    """Generate a 5-item week plan based on the topic and voice profile."""
    print("--- Generating Week Plan ---")
    model = check_api_key()
    topic = state['topic']
    voice_profile = load_voice_profile(state['voice_file'])
    
    prompt = f"""
    Based on the topic "{topic}" and the following voice profile, create a 5-day content plan.
    For each day, provide a unique title, a hook to grab attention, a key point to discuss, and a call to action (CTA).
    Return the plan as a JSON array of 5 objects.

    Voice Profile:
    {json.dumps(voice_profile, indent=2)}

    JSON Array Format:
    [
        {{"title": "...", "hook": "...", "key_point": "...", "CTA": "..."}},
        ...
    ]
    """
    
    response = model.generate_content(prompt)
    plan = clean_json_response(response.text)
    
    if not plan or not isinstance(plan, list) or len(plan) != 5:
        print("Error: Failed to generate a valid 5-item week plan.")
        # Fallback to a dummy plan to avoid crashing
        plan = [{"title": "Error", "hook": "Error", "key_point": "Error", "CTA": "Error"}] * 5

    state['week_plan'] = plan
    return state

def draft_node(state: AgentState) -> AgentState:
    """Draft a LinkedIn-style post for each item in the week plan."""
    print("--- Drafting Posts ---")
    model = check_api_key()
    week_plan = state['week_plan']
    voice_profile = load_voice_profile(state['voice_file'])
    drafts = []

    for i, item in enumerate(week_plan):
        print(f"Drafting post {i+1}/5: {item.get('title', 'No Title')}")
        prompt = f"""
        Draft a LinkedIn-style post based on the following plan and voice profile.
        The post should be between 100-140 words, focus on a single powerful idea, and provide a clear takeaway.
        Do NOT use hashtags, emojis, or external links.
        End with the provided CTA or a reflective question.

        Plan Item:
        {json.dumps(item, indent=2)}

        Voice Profile:
        {json.dumps(voice_profile, indent=2)}
        """
        response = model.generate_content(prompt)
        drafts.append({"title": item.get('title', 'No Title'), "draft": response.text})

    state['drafts'] = drafts
    return state

def reflect_node(state: AgentState) -> AgentState:
    """Critique and revise each draft."""
    print("--- Reflecting and Revising Posts ---")
    model = check_api_key()
    drafts = state['drafts']
    voice_profile = load_voice_profile(state['voice_file'])
    revised_posts = {}

    for i, item in enumerate(drafts):
        print(f"Revising post {i+1}/5: {item['title']}")
        prompt = f"""
        Critique the following draft based on the voice profile.
        Provide a strict JSON object with scores (0-5 for clarity, specificity, originality, voice_fit),
        a list of 3 concrete edits, and the fully revised text.

        Draft:
        "{item['draft']}"

        Voice Profile:
        {json.dumps(voice_profile, indent=2)}

        Return ONLY a JSON object in this exact format:
        {{
          "scores": {{"clarity": int, "specificity": int, "originality": int, "voice_fit": int}},
          "edits": ["edit 1", "edit 2", "edit 3"],
          "revised_text": "The full revised post text here."
        }}
        """
        response = model.generate_content(prompt)
        reflection = clean_json_response(response.text)

        if not reflection:
            # Fallback if JSON parsing fails
            reflection = {
                "scores": {"clarity": 0, "specificity": 0, "originality": 0, "voice_fit": 0},
                "edits": ["Failed to parse reflection."],
                "revised_text": item['draft'] # Fallback to original draft
            }
        
        revised_posts[f"post_{i+1:02d}"] = reflection

    state['revised_posts'] = revised_posts
    return state

# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(description="AI Content Agent")
    parser.add_argument("--topic", type=str, required=True, help="The central topic for content generation.")
    parser.add_argument("--voice-file", type=str, required=True, help="Path to the JSON voice profile.")
    args = parser.parse_args()

    # --- Graph Definition ---
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("draft", draft_node)
    graph.add_node("reflect", reflect_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "draft")
    graph.add_edge("draft", "reflect")
    graph.add_edge("reflect", END)

    app = graph.compile()

    # --- Run the agent ---
    initial_state = {"topic": args.topic, "voice_file": args.voice_file}
    final_state = app.invoke(initial_state)

    # --- Save artifacts ---
    session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("artifacts", f"session_{session_id}")
    os.makedirs(output_dir, exist_ok=True)

    def save_json(data, filename):
        path = os.path.join(output_dir, filename)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved {filename} to {path}")

    save_json(final_state.get('week_plan', {}), "week_plan.json")
    save_json(final_state.get('drafts', {}), "drafts.json")
    save_json(final_state.get('revised_posts', {}), "revised_posts.json")

    # --- Pretty-print to stdout ---
    print("\n\n--- FINAL OUTPUT ---")
    print("\n--- WEEK PLAN ---")
    print(json.dumps(final_state.get('week_plan', {}), indent=2))
    print("\n--- DRAFTS ---")
    print(json.dumps(final_state.get('drafts', {}), indent=2))
    print("\n--- REVISED POSTS ---")
    print(json.dumps(final_state.get('revised_posts', {}), indent=2))
    print(f"\nArtifacts saved in: {output_dir}")


if __name__ == "__main__":
    main()

