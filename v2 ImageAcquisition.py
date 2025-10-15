import os
from dotenv import load_dotenv
import re
import requests
from serpapi import GoogleSearch
from pathlib import Path
from typing import List, Dict
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import sys

# --- CONFIGURATION ---
# Load environment variables from .env file
load_dotenv()

# --- API Keys Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

# --- Gemini models to use ---
image_generation_model = "imagen-4.0-fast-generate-001"
text_generation_model = "gemini-2.5-flash"

# --- Initialize Gemini client ---
from google import genai
client = genai.Client(api_key=GEMINI_API_KEY)


#=================================================================================
#---------------------------------------------------------------------------------
#       EXTRACT TOPICS AND CREATE FOLDERS
#---------------------------------------------------------------------------------
#=================================================================================

def extract_topics(script_content: str, model_name: str) -> List[str]:
    """
    Uses the selected Gemini model to extract key topics from the script.
    """
    print("\n🔍 Extracting topics from script...")
    try:
        prompt = (
            f"Analyze the following YouTube script, which is divided into chapters. "
            f"Identify only the distinct vegetables, fruits, or key gardening topics explicitly mentioned across the entire script. "
            f"Avoid listing duplicates or overly similar terms. "
            f"Respond with a concise, comma-separated list of unique topics only, focusing the on the significant topics. "
            f"Use underscores instead of spaces for multi-word topics (e.g., Pest_Control). "
            f"Do not include any explanations or extra text. "
            f"\n\nSCRIPT:\n{script_content}"
        )

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )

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


#=================================================================================
#---------------------------------------------------------------------------------
#       IMAGE SEARCH AND DOWNLOAD
#---------------------------------------------------------------------------------
#=================================================================================

def _generate_search_queries(topic: str, quantity: int, text_model_name: str) -> list[str]:
    """Uses Gemini to generate effective search queries for finding images."""
    print(f"  - 🧠 Generating {quantity} search queries for '{topic}'...")
    try:

        prompt = (
            f"For the gardening topic '{topic.replace('_', ' ')}', generate {quantity} unique and effective Google Image search queries. "
            f"The goal is to find high-quality, non-watermarked, free-to-use stock photos suitable for a YouTube video. "
            f"Each query must include keywords that strongly imply a 16:9 aspect ratio, such as 'cinematic', 'widescreen', or 'banner'. "
            f"Vary the queries to get different styles, like 'realistic photo', 'vibrant color', 'macro close-up'.\n"
            f"Make the search query a Google Image search friendly. "
            f"Respond with each query on a new line, and nothing else."
        )
        response = client.models.generate_content(
            model=text_model_name,
            contents=prompt,
        )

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



#=================================================================================
#---------------------------------------------------------------------------------
#       GENERATE IMAGE PROMPTS AND CREATE IMAGES
#---------------------------------------------------------------------------------
#=================================================================================

def _generate_image_prompts(topic: str, quantity: int, text_model_name: str) -> list[str]:
    """Uses a text model to generate a list of diverse image prompts."""
    print(f"  - 🧠 Generating {quantity} creative prompts for '{topic}'...")
    try:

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
        response = client.models.generate_content(
            model=text_model_name,
            contents=prompt_for_prompts,
        )

        image_prompts = response.text.strip().split('\n')
        print(f"    ✅ Successfully generated {len(image_prompts)} prompts.")
        return image_prompts
    except Exception as e:
        print(f"    ❌ Error during prompt generation: {e}")
        return []

def _generate_single_image(img_prompt: str, img_gen_model: str, output_path: Path) -> Path | None:

    result = client.models.generate_images(
        model=img_gen_model,
        prompt=img_prompt,
        config=dict(
            number_of_images=1,  # 1 to 4 (always 1 for the ultra model)
            output_mime_type="image/jpeg",
            person_generation="ALLOW_ADULT",  # 'ALLOW_ALL' (but not in Europe/Mena), 'DONT_ALLOW' or 'ALLOW_ADULT'
            aspect_ratio="16:9"  # "1:1", "3:4", "4:3", "9:16", or "16:9"
        )
    )

    for generated_image in result.generated_images:
        image = Image.open(BytesIO(generated_image.image.image_bytes))
        image.save(output_path)

    return output_path

def generate_images_for_topic(topic: str, base_dir: str, quantity: int, text_model_name: str, img_gen_model: str):
    """
    Generates a specified quantity of images for a topic using AI image generation.
    """
    if quantity <= 0:
        return

    print(f"\n🖼️  Generating {quantity} AI images for '{topic}'...")
    output_path = Path(base_dir) / topic
    output_path.mkdir(exist_ok=True)

    # 1. Generate diverse image prompts using the text model
    image_prompts = _generate_image_prompts(topic, quantity * 2, text_model_name)
    if not image_prompts:
        print("    - ⚠️ Could not generate image prompts. Skipping image generation.")
        return

    # 2. Generate images for each prompt until we reach the desired quantity
    generated_count = 0
    for img_prompt in image_prompts:
        if generated_count >= quantity:
            break

        try:
            img_filename = f"generated_image_{generated_count + 1}.jpg"
            img_output_path = output_path / img_filename
            print(f"  - 🖌️ Generating image {generated_count + 1}/{quantity} with prompt: \"{img_prompt}\"")
            result_path = _generate_single_image(img_prompt, img_gen_model, img_output_path)
            if result_path and result_path.exists():
                generated_count += 1
                print(f"      ✅ Saved ({generated_count}/{quantity}): {img_filename}")
            else:
                print(f"      ❌ Failed to generate image for prompt: \"{img_prompt}\"")
        except Exception as e:
            print(f"      ❌ Error during image generation: {e}")

    # 3. Final summary
    if generated_count < quantity:
        print(f"    - ⚠️ Warning: Only generated {generated_count} of {quantity} requested images for '{topic}'.")
    else:
        print(f"    - ✨ Successfully generated {generated_count} images for '{topic}'.")



#=================================================================================
#---------------------------------------------------------------------------------
#       MAIN PROCESS
#---------------------------------------------------------------------------------
#=================================================================================

def main(script_file_path: str, output_directory: str, img_count_download: int, img_count_generate: int):

    # Phase 1: Read Script and Select Model
    try:
        with open(script_file_path, "r", encoding="utf-8") as f:
            script_content = f.read()
    except FileNotFoundError:
        print(f"❌ CRITICAL ERROR: Script file not found at '{script_file_path}'")
        return

    # Phase 2: Extract Topics and Create Folders
    topics = extract_topics(script_content, text_generation_model)
    if not topics:
        print("❌ No topics were extracted. Exiting.")
        return

    create_topic_folders(output_directory, topics)

    # Phase 3: Acquire Images for Each Topic
    for topic in topics:
        print(f"\n{'=' * 50}\nProcessing Topic: {topic}\n{'=' * 50}")

        # Download existing images from the web
        download_images_for_topic(topic, output_directory, img_count_download, text_generation_model)

        # Generate new images using AI
        generate_images_for_topic(topic, output_directory, img_count_generate, text_generation_model, image_generation_model)

    print(f"\n\n🎉 --- Automation Complete! --- 🎉")
    print(f"All assets have been organized in the '{output_directory}' folder.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python main.py <script_file_path> <output_directory>")
    else:
        script_path = sys.argv[1]
        output_dir = sys.argv[2]
        download_cnt = sys.argv[3]
        generate_cnt = sys.argv[4]
        main(script_path, output_dir, int(download_cnt), int(generate_cnt))