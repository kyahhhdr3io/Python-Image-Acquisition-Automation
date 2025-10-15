# create_env.py
# Content to be written to the .env file

env_content = """GEMINI_API_KEY="API KEY"
SERPAPI_API_KEY="API KEY"
"""

# Create and write to .env file
with open(".env", "w") as f:
    f.write(env_content)

print(".env file created successfully!")

import os
import re
import time
import requests
import google.generativeai as genai
from serpapi import GoogleSearch
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# --- CONFIGURATION ---
# Load environment variables from .env file
load_dotenv()

# --- API Keys Configuration ---
# WARNING: Keep your API keys secret and secure.
# Do not share them publicly or commit them to version control.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

# --- Project Parameters ---
SCRIPT_FILE_PATH = "garden_video06.txt"
OUTPUT_DIRECTORY = "image_assets"
IMAGES_TO_DOWNLOAD = 2  # Quantity of images to download per topic
IMAGES_TO_GENERATE = 2  # Quantity of images to generate per topic
# Specify the model for generating images. Imagen 4 is a powerful choice.
IMAGE_GENERATION_MODEL = "gemini-2.5-flash-image"

# Configure the Gemini API client
genai.configure(api_key=GEMINI_API_KEY)


# --- HELPER FUNCTIONS ---

def select_gemini_model(script_content: str) -> str:
    """
    Analyzes the script's complexity to select the most suitable Gemini model for text tasks.
    A simple heuristic is used: word count.
    - Short/Simple scripts (< 700 words): Use Flash for speed and cost-efficiency.
    - Long/Complex scripts (>= 700 words): Use Pro for deeper understanding and quality.
    """
    word_count = len(script_content.split())
    print(f"📄 Script analysis: {word_count} words found.")

    if word_count < 700:
        model = "gemini-2.5-flash"
        print(f"✅ Text model selected: {model} (Optimized for speed and efficiency).")
    else:
        model = "gemini-2.5-pro"
        print(f"✅ Text model selected: {model} (Optimized for complex analysis and high-quality generation).")
    return model


def extract_topics(script_content: str, model_name: str) -> List[str]:
    """
    Uses the selected Gemini model to extract key topics from the script.
    """
    print("\n🔍 Extracting topics from script...")
    try:
        model = genai.GenerativeModel(model_name)
        prompt = (
            "Analyze the following YouTube script. Identify every distinct vegetable, "
            "fruit, or main gardening topic mentioned. Respond with only a "
            "comma-separated list of these topics. Use underscores instead of spaces "
            "for multi-word topics (e.g., Pest_Control). Do not include any other text."
            f"\n\nSCRIPT:\n{script_content}"
        )
        response = model.generate_content(prompt)

        # Clean up the response to get a pure list
        topics_raw = response.text.strip()
        topics = [re.sub(r'[^a-zA-Z0-9_]', '', topic).strip() for topic in topics_raw.split(',')]

        print(f"👍 Topics identified: {', '.join(topics)}")
        return topics
    except Exception as e:
        print(f"❌ Error during topic extraction: {e}")
        return []


def create_topic_folders(base_dir: str, topics: List[str]):
    """
    Creates a directory for each identified topic.
    """
    print("\n📁 Creating project folders...")
    base_path = Path(base_dir)
    base_path.mkdir(exist_ok=True)
    for topic in topics:
        folder_path = base_path / topic
        folder_path.mkdir(exist_ok=True)
        print(f"   - Created: {folder_path}")


def _generate_search_queries(topic: str, quantity: int, text_model_name: str) -> list[str]:
    """Uses Gemini to generate effective search queries for finding images."""
    print(f"  - 🧠 Generating {quantity} search queries for '{topic}'...")
    try:
        text_model = genai.GenerativeModel(text_model_name)
        prompt = (
            f"For the gardening topic '{topic.replace('_', ' ')}', generate {quantity} unique and effective Google Image search queries. "
            f"The goal is to find high-quality, non-watermarked, free-to-use stock photos suitable for a YouTube video. "
            f"Each query must include keywords that strongly imply a 16:9 aspect ratio, such as 'cinematic', 'widescreen', or 'banner'. "
            f"Vary the queries to get different styles, like 'realistic photo', 'vibrant color', 'macro close-up'.\n"
            f"Make the search query a Google Image search friendly. "
            f"Respond with each query on a new line, and nothing else."
        )
        response = text_model.generate_content(prompt)
        queries = [q.strip() for q in response.text.strip().split('\n') if q.strip()]
        print(f"    ✅ Successfully generated {len(queries)} search queries.")
        return queries
    except Exception as e:
        print(f"    ❌ Error generating search queries: {e}")
        return []


def _download_and_validate_image(
        image_info: Dict,
        output_path: Path,
        download_counter: Dict,
        max_downloads: int,
        lock: threading.Lock
) -> bool:
    """Worker function to download, validate, and save a single image in a thread-safe way."""
    with lock:
        if download_counter['count'] >= max_downloads:
            return False  # Stop if we already have enough images

    try:
        image_url = image_info.get("original")
        if not image_url:
            return False

        # Heuristic filter for paid stock photo sites that often have watermarks
        source_link = image_info.get("link", "").lower()
        watermark_domains = ["shutterstock", "istockphoto", "gettyimages", "alamy", "depositphotos", "adobestock"]
        if any(domain in source_link for domain in watermark_domains):
            return False

        # Download image with a timeout
        response = requests.get(image_url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        img_data = BytesIO(response.content)

        # Validate image and aspect ratio using Pillow
        with Image.open(img_data) as img:
            width, height = img.size
            if height > 0:
                aspect_ratio = width / height
                # Check for a 16:9-like aspect ratio (1.777) with some tolerance
                if 1.7 <= aspect_ratio <= 1.8:
                    with lock:
                        # Re-check the counter inside the lock to prevent race conditions
                        if download_counter['count'] < max_downloads:
                            download_counter['count'] += 1
                            count = download_counter['count']
                            filename = f"downloaded_image_{count}.jpg"
                            # Convert to RGB to ensure compatibility and save
                            img.convert("RGB").save(output_path / filename)
                            print(f"      ✅ Saved ({count}/{max_downloads}): {filename} (Ratio: {aspect_ratio:.2f})")
                            return True
    except (requests.RequestException, UnidentifiedImageError, IOError, KeyError):
        # Silently ignore errors for any single problematic image
        pass
    return False


def download_images_for_topic(topic: str, base_dir: str, quantity: int, text_model_name: str):
    """
    Finds and downloads a specified quantity of high-quality, 16:9 images for a topic.
    This function is multi-threaded for efficient downloading and validation.
    """
    if quantity <= 0:
        return

    print(f"\n⬇️  Downloading {quantity} images for '{topic}'...")
    output_path = Path(base_dir) / topic
    output_path.mkdir(exist_ok=True)

    # 1. Generate effective search queries using the AI model
    # We generate more queries than needed to have backup options
    search_queries = _generate_search_queries(topic, quantity * 2, text_model_name)
    if not search_queries:
        print("    - ⚠️ Could not generate search queries. Skipping download.")
        return

    # 2. Set up thread-safe counter and lock
    download_counter = {'count': 0}
    lock = threading.Lock()

    # 3. Use a thread pool to search and download in parallel
    with ThreadPoolExecutor(max_workers=10) as executor:
        for query in search_queries:
            with lock:
                if download_counter['count'] >= quantity:
                    break

            print(f"  - 🔎 Searching with query: \"{query}\"")
            try:
                search = GoogleSearch({
                    "q": query,
                    "tbm": "isch",  # Image search
                    "api_key": SERPAPI_API_KEY
                })
                results = search.get_dict()
                image_results = results.get("images_results", [])

                if not image_results:
                    print(f"    - No results for this query.")
                    continue

                # Submit download and validation tasks for each image result
                futures = [
                    executor.submit(
                        _download_and_validate_image,
                        img_info,
                        output_path,
                        download_counter,
                        quantity,
                        lock
                    ) for img_info in image_results
                ]

                # This loop just ensures we move to the next query once tasks are submitted
                for future in as_completed(futures):
                    with lock:
                        if download_counter['count'] >= quantity:
                            break  # Exit early if we've met the quota

            except Exception as e:
                print(f"    - ❌ Error during search with SerpApi: {e}")

    # 4. Final summary
    final_count = download_counter['count']
    if final_count < quantity:
        print(f"    - ⚠️ Warning: Only downloaded {final_count} of {quantity} requested images for '{topic}'.")
    else:
        print(f"    - ✨ Successfully downloaded {final_count} images for '{topic}'.")


def _generate_image_prompts(topic: str, quantity: int, text_model_name: str) -> list[str]:
    """Uses a text model to generate a list of diverse image prompts."""
    print(f"  - 🧠 Generating {quantity} creative prompts for '{topic}'...")
    try:
        text_model = genai.GenerativeModel(text_model_name)
        prompt_for_prompts = (
            f"You are an expert AI art prompt engineer. Generate {quantity} unique, creative, and visually diverse "
            f"text-to-image prompts for the topic '{topic.replace('_', ' ')}'. "
            f"For each prompt, vary the composition, setting, lighting, and context. For example, include "
            f"perspectives like 'close-up macro shot', 'wide angle cinematic view', or 'from a low angle'. "
            f"Suggest different environments like 'in a rustic garden', 'on a clean kitchen counter', or 'at a bustling farmer's market'. "
            f"Incorporate varied lighting such as 'warm morning sunlight', 'dramatic side lighting', or 'soft, diffused light'. "
            f"Each prompt must explicitly include these style constraints: "
            f"'photorealistic, professional photography, cinematic, ultra-high detail, 16:9 aspect ratio, no watermarks'. "
            f"Respond with each prompt on a one new line (\\n) to separate the prompts, and nothing else."
            f"Include this at the end of the prompt: "
            f"Do not use potentially sensitive words. "
            f"Do not include the names of real people. "
            f"Do not include dangerous acts or harmful content. "
            f"Do not include ambiguous language. "
            f"Do NOT include text, numbers, characters or ` on the response. "
            f"Do NOT include other elements on the response such us explanations, formatting, etc. "
            f"Your response should be IMAGE data only. "
        )

        response = text_model.generate_content(prompt_for_prompts)
        image_prompts = response.text.strip().split('\n')
        print(f"    ✅ Successfully generated {len(image_prompts)} prompts.")
        return image_prompts
    except Exception as e:
        print(f"    ❌ Error during prompt generation: {e}")
        return []


def _generate_single_image(
        img_prompt: str,
        image_model: genai.GenerativeModel,
        output_path: Path,
        retries: int = 2,
        backoff_factor: int = 2
) -> Path | None:
    """Generates and saves a single image from a prompt with retry logic."""
    for attempt in range(retries + 1):
        try:
            images = image_model.generate_content(
                img_prompt,
                generation_config={"candidate_count": 1}
            )

            if not images.candidates:
                # Prompt was blocked by safety filters
                block_reason = images.prompt_feedback.block_reason.name
                print(f"     ❌ Blocked ({block_reason}): \"{img_prompt[:80]}...\"")
                return None

            # Ensure the response part exists and has data
            part = images.candidates[0].content.parts[0]
            if not hasattr(part, 'inline_data') or not hasattr(part.inline_data, 'data'):
                print(f"     ❌ Invalid response (no image data) for prompt.")
                return None

            image_data = part.inline_data.data
            image = Image.open(BytesIO(image_data))
            image.save(output_path)
            return output_path

        except UnidentifiedImageError:
            print(f"     ❌ Failed (model returned text instead of image) for prompt.")
            print(images)
            return None  # Don't retry if the model is giving bad data
        except Exception as e:
            print(f"     ❌ API Error: {e}. Retrying in {backoff_factor ** attempt}s...")
            if attempt < retries:
                time.sleep(backoff_factor ** attempt)
            else:
                print(f"     ❌ Failed after {retries} retries for prompt: \"{img_prompt[:80]}...\"")
                return None
    return None


# --- Main Function ---

def generate_images_for_topic(topic: str, base_dir: str, quantity: int, text_model_name: str, image_model_name: str):
    """
    Generates diverse, high-quality images for a topic using parallel generation,
    robust error handling, and improved prompting.
    """
    print(f"\n🎨 Generating {quantity} images for '{topic}' using {image_model_name}...")
    output_path = Path(base_dir) / topic
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Generate image prompts
    image_prompts = _generate_image_prompts(topic, quantity, text_model_name)
    if not image_prompts:
        print("   - ⚠️ Could not proceed without image prompts.")
        return

    # 2. Initialize image model and start parallel generation
    image_model = genai.GenerativeModel(image_model_name)
    generated_count = 0

    print(f"  - 🚀 Starting parallel generation for {len(image_prompts)} prompts...")
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_prompt = {
            executor.submit(
                _generate_single_image,
                prompt,
                image_model,
                output_path / f"generated_image_{i + 1}.png"
            ): prompt
            for i, prompt in enumerate(image_prompts)
        }

        for future in as_completed(future_to_prompt):
            result_path = future.result()
            if result_path:
                generated_count += 1
                print(f"     ✅ Saved ({generated_count}/{quantity}): {result_path.name}")

    if generated_count < quantity:
        print(f"   - ⚠️ Warning: Only generated {generated_count}/{quantity} images for '{topic}'.")
    else:
        print(f"   - ✨ Successfully generated {generated_count} images for '{topic}'.")


# --- MAIN EXECUTION ---

def main():
    """
    Main function to orchestrate the entire resource gathering process.
    """
    print("--- Image Acquisition Automation ---")

    # Validate API Key setup
    if not GEMINI_API_KEY or not SERPAPI_API_KEY:
        print("❌ CRITICAL ERROR: API keys are not configured.")
        print("Please create a .env file with your GEMINI_API_KEY and SERPAPI_API_KEY.")
        return

    # Phase 1: Read Script and Select Model
    try:
        with open(SCRIPT_FILE_PATH, "r", encoding="utf-8") as f:
            script_content = f.read()
    except FileNotFoundError:
        print(f"❌ CRITICAL ERROR: Script file not found at '{SCRIPT_FILE_PATH}'")
        return

    text_model_choice = select_gemini_model(script_content)

    # Phase 2: Extract Topics and Create Folders
    topics = extract_topics(script_content, text_model_choice)
    if not topics:
        print("❌ No topics were extracted. Exiting.")
        return

    create_topic_folders(OUTPUT_DIRECTORY, topics)

    # if IMAGES_TO_DOWNLOAD > 0:
    #     download_images(topics, OUTPUT_DIRECTORY, IMAGES_TO_DOWNLOAD)
    # else:
    #     print("\n⏭️  Skipping image download because IMAGES_TO_DOWNLOAD is set to 0.")

    # Phase 3: Acquire Images for Each Topic
    for topic in topics:
        print(f"\n{'=' * 50}\nProcessing Topic: {topic}\n{'=' * 50}")
        # Download existing images from the web
        download_images_for_topic(topic, OUTPUT_DIRECTORY, IMAGES_TO_DOWNLOAD, text_model_choice)
        # Generate new images using AI
        generate_images_for_topic(topic, OUTPUT_DIRECTORY, IMAGES_TO_GENERATE, text_model_choice,
                                  IMAGE_GENERATION_MODEL)

    print(f"\n\n🎉 --- Automation Complete! --- 🎉")
    print(f"All assets have been organized in the '{OUTPUT_DIRECTORY}' folder.")


if __name__ == "__main__":
    main()