"""
Brazilian Pasture Synthetic Image Generator - Gradio App
Web interface for generating synthetic images of Brazilian pasture species

Deployed on Hugging Face Spaces
Repository: https://github.com/Kiwiabacaxi/img-sinth
"""

import gradio as gr
import torch
import json
import os
from typing import List, Tuple, Optional
from datetime import datetime
from PIL import Image

from core_pipeline import GrassImageGenerator
from prompt_manager import PromptManager


# ========================================
# GLOBAL STATE
# ========================================

# Initialize managers
prompt_manager = PromptManager()
generator = None  # Will be initialized on first generation

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN")  # Set in HF Space secrets
DEFAULT_MODEL = "stabilityai/stable-diffusion-3.5-medium"


# ========================================
# HELPER FUNCTIONS
# ========================================

def initialize_generator():
    """Initialize generator on first use"""
    global generator
    if generator is None:
        print("🔄 Initializing generator...")
        generator = GrassImageGenerator(
            model_id=DEFAULT_MODEL,
            enable_optimizations=True,
            hf_token=HF_TOKEN
        )
        success = generator.load_model()
        if not success:
            raise RuntimeError("Failed to load model")
        print("✅ Generator ready!")
    return generator


def get_condition_choices(species: str) -> List[str]:
    """Get condition choices for selected species"""
    prompts = prompt_manager.get_species_prompts(species)
    return [p.display_name for p in prompts]


def species_name_to_key(display_name: str) -> str:
    """Convert display name to species key"""
    mapping = {
        'Brachiaria brizantha': 'brachiaria',
        'Panicum maximum': 'panicum',
        'Cynodon dactylon': 'cynodon'
    }
    return mapping.get(display_name, display_name.lower())


def condition_name_to_key(display_name: str) -> str:
    """Convert condition display name to key"""
    mapping = {
        'Brachiaria - Saúde Ótima': 'saude_otima',
        'Brachiaria - Boa Condição': 'boa_condicao',
        'Brachiaria - Estresse Moderado': 'estresse_moderado',
        'Panicum - Vigor Excelente': 'vigor_excelente',
        'Panicum - Crescimento Adequado': 'crescimento_adequado',
        'Panicum - Vigor em Declínio': 'vigor_declinio',
        'Cynodon - Condição Premium': 'condicao_premium',
        'Cynodon - Qualidade Padrão': 'qualidade_padrao',
        'Cynodon - Cobertura Rarefeita': 'cobertura_rarefeita'
    }
    return mapping.get(display_name, '')


# ========================================
# MAIN GENERATION FUNCTION
# ========================================

def generate_images(
    species_display: str,
    condition_display: str,
    num_images: int,
    guidance_scale: float,
    num_steps: int,
    use_random_seed: bool,
    manual_seed: int,
    use_advanced: bool,
    custom_positive: str,
    custom_negative: str,
    progress=gr.Progress()
) -> Tuple[List[Image.Image], str, str]:
    """
    Main generation function called by Gradio interface

    Returns:
        Tuple of (images, metadata_json, status_message)
    """
    try:
        # Initialize generator
        progress(0.1, desc="Initializing generator...")
        gen = initialize_generator()

        # Get prompt configuration
        species_key = species_name_to_key(species_display)
        condition_key = condition_name_to_key(condition_display)

        progress(0.2, desc="Loading prompt configuration...")

        if use_advanced and custom_positive.strip():
            # Use custom prompts
            positive_prompt = custom_positive
            negative_prompt = custom_negative
            prompt_source = "custom"
        else:
            # Use validated prompts
            prompt_config = prompt_manager.get_prompt_by_species_condition(
                species_key,
                condition_key
            )

            if prompt_config is None:
                return [], "{}", f"❌ Error: Prompt not found for {species_display} - {condition_display}"

            positive_prompt = prompt_config.positive
            negative_prompt = prompt_config.negative
            prompt_source = "validated"

        # Determine seed
        seed = None if use_random_seed else manual_seed

        # Generate images
        progress(0.3, desc=f"Generating {num_images} image(s)...")

        results = []
        metadata_list = []

        for i in range(num_images):
            progress(
                0.3 + (0.6 * (i / num_images)),
                desc=f"Generating image {i+1}/{num_images}..."
            )

            image, metadata = gen.generate_image(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                seed=seed if seed is not None else None
            )

            # Add extra metadata
            metadata.update({
                'species': species_display,
                'condition': condition_display,
                'prompt_source': prompt_source,
                'image_index': i + 1,
                'total_images': num_images
            })

            results.append(image)
            metadata_list.append(metadata)

            # Cleanup after each image
            if (i + 1) % 3 == 0:
                gen.cleanup_memory()

        progress(0.95, desc="Finalizing...")

        # Create metadata JSON
        metadata_json = json.dumps(metadata_list, indent=2)

        # Create status message
        total_time = sum(m.get('generation_time', 0) for m in metadata_list if 'generation_time' in m)
        status = f"""
✅ **Generation Complete!**

📊 **Summary:**
- Images generated: {len(results)}
- Species: {species_display}
- Condition: {condition_display}
- Guidance scale: {guidance_scale}
- Steps: {num_steps}
- Prompt source: {prompt_source}

💾 **Memory Usage:**
{json.dumps(gen.get_memory_usage(), indent=2)}

🎯 **Seeds used:**
{', '.join(str(m['seed']) for m in metadata_list)}
"""

        progress(1.0, desc="Done!")

        return results, metadata_json, status

    except Exception as e:
        error_msg = f"❌ **Error during generation:**\n\n```\n{str(e)}\n```"
        return [], "{}", error_msg


# ========================================
# UPDATE FUNCTIONS
# ========================================

def update_condition_dropdown(species: str):
    """Update condition dropdown when species changes"""
    species_key = species_name_to_key(species)
    prompts = prompt_manager.get_species_prompts(species_key)
    choices = [p.display_name for p in prompts]
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


def update_prompt_preview(species: str, condition: str):
    """Update prompt preview when selection changes"""
    species_key = species_name_to_key(species)
    condition_key = condition_name_to_key(condition)

    prompt_config = prompt_manager.get_prompt_by_species_condition(
        species_key,
        condition_key
    )

    if prompt_config:
        preview = f"""
### {prompt_config.display_name}

**Description:** {prompt_config.description}

**Positive Prompt:**
```
{prompt_config.positive}
```

**Negative Prompt:**
```
{prompt_config.negative}
```
"""
        return preview
    else:
        return "Select species and condition to see prompt preview."


# ========================================
# GRADIO INTERFACE
# ========================================

def create_interface():
    """Create Gradio interface"""

    with gr.Blocks(
        theme=gr.themes.Soft(),
        title="Brazilian Pasture Synthetic Image Generator"
    ) as app:

        gr.Markdown("""
# 🌱 Brazilian Pasture Synthetic Image Generator

Generate realistic synthetic images of Brazilian pasture species using **Stable Diffusion 3.5 Medium**.

**Features:**
- ✅ 3 grass species (Brachiaria, Panicum, Cynodon)
- ✅ 9 validated quality conditions
- ✅ Reproducible with seeds
- ✅ High quality (1024x1024)
- ✅ Batch generation

**Based on validated production notebook:** `Colab_A100_GrassGeneration_100imgs.ipynb`
""")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 🎨 Generation Settings")

                # Species selection
                species_dropdown = gr.Dropdown(
                    choices=[
                        "Brachiaria brizantha",
                        "Panicum maximum",
                        "Cynodon dactylon"
                    ],
                    label="Grass Species",
                    value="Brachiaria brizantha",
                    info="Select the grass species to generate"
                )

                # Condition selection
                condition_dropdown = gr.Dropdown(
                    choices=get_condition_choices("brachiaria"),
                    label="Pasture Condition",
                    value="Brachiaria - Saúde Ótima",
                    info="Quality/health condition of the pasture"
                )

                # Number of images
                num_images_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    step=1,
                    value=1,
                    label="Number of Images",
                    info="How many images to generate (1-10)"
                )

                gr.Markdown("### ⚙️ Generation Parameters")

                # Guidance scale
                guidance_slider = gr.Slider(
                    minimum=4.0,
                    maximum=8.0,
                    step=0.5,
                    value=5.5,
                    label="Guidance Scale",
                    info="How closely to follow the prompt (4.5-7.0 recommended)"
                )

                # Steps
                steps_slider = gr.Slider(
                    minimum=20,
                    maximum=50,
                    step=5,
                    value=30,
                    label="Inference Steps",
                    info="More steps = better quality but slower (28-35 recommended)"
                )

                gr.Markdown("### 🎲 Seed Control")

                # Seed options
                random_seed_checkbox = gr.Checkbox(
                    value=True,
                    label="Use Random Seed",
                    info="Generate different images each time"
                )

                manual_seed_number = gr.Number(
                    value=42,
                    label="Manual Seed",
                    precision=0,
                    info="For reproducible generation (when random is off)"
                )

                # Advanced mode
                with gr.Accordion("🔧 Advanced Options", open=False):
                    use_advanced_checkbox = gr.Checkbox(
                        value=False,
                        label="Use Custom Prompts",
                        info="Override validated prompts with your own"
                    )

                    custom_positive_textbox = gr.Textbox(
                        label="Custom Positive Prompt",
                        placeholder="Enter your custom positive prompt...",
                        lines=3
                    )

                    custom_negative_textbox = gr.Textbox(
                        label="Custom Negative Prompt",
                        placeholder="Enter your custom negative prompt...",
                        lines=2
                    )

                # Generate button
                generate_button = gr.Button(
                    "🚀 Generate Images",
                    variant="primary",
                    size="lg"
                )

            with gr.Column(scale=2):
                gr.Markdown("## 🖼️ Generated Images")

                # Output gallery
                output_gallery = gr.Gallery(
                    label="Results",
                    show_label=True,
                    columns=3,
                    rows=2,
                    height="auto",
                    object_fit="contain"
                )

                # Status message
                status_markdown = gr.Markdown("Ready to generate images! Configure settings and click Generate.")

                # Metadata
                with gr.Accordion("📋 Generation Metadata", open=False):
                    metadata_json = gr.JSON(label="Detailed Metadata")

        # Prompt preview section
        with gr.Row():
            with gr.Column():
                gr.Markdown("## 📝 Prompt Preview")
                prompt_preview_markdown = gr.Markdown(
                    "Select species and condition to see prompt preview."
                )

        # ========================================
        # EVENT HANDLERS
        # ========================================

        # Update condition dropdown when species changes
        species_dropdown.change(
            fn=update_condition_dropdown,
            inputs=[species_dropdown],
            outputs=[condition_dropdown]
        )

        # Update prompt preview
        species_dropdown.change(
            fn=update_prompt_preview,
            inputs=[species_dropdown, condition_dropdown],
            outputs=[prompt_preview_markdown]
        )

        condition_dropdown.change(
            fn=update_prompt_preview,
            inputs=[species_dropdown, condition_dropdown],
            outputs=[prompt_preview_markdown]
        )

        # Generate button
        generate_button.click(
            fn=generate_images,
            inputs=[
                species_dropdown,
                condition_dropdown,
                num_images_slider,
                guidance_slider,
                steps_slider,
                random_seed_checkbox,
                manual_seed_number,
                use_advanced_checkbox,
                custom_positive_textbox,
                custom_negative_textbox
            ],
            outputs=[
                output_gallery,
                metadata_json,
                status_markdown
            ]
        )

        # Examples
        gr.Markdown("## 💡 Examples")
        gr.Examples(
            examples=[
                ["Brachiaria brizantha", "Brachiaria - Saúde Ótima", 1, 5.5, 30, True, 42],
                ["Panicum maximum", "Panicum - Vigor Excelente", 2, 6.0, 35, True, 42],
                ["Cynodon dactylon", "Cynodon - Condição Premium", 1, 5.0, 28, False, 12345],
            ],
            inputs=[
                species_dropdown,
                condition_dropdown,
                num_images_slider,
                guidance_slider,
                steps_slider,
                random_seed_checkbox,
                manual_seed_number
            ],
            label="Try these example configurations"
        )

        # Footer
        gr.Markdown("""
---
### 📚 About

This app generates synthetic images of Brazilian pasture species using Stable Diffusion 3.5 Medium.

**Repository:** [github.com/Kiwiabacaxi/img-sinth](https://github.com/Kiwiabacaxi/img-sinth)

**Model:** [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)

**Use Cases:**
- Training YOLO models for pasture analysis
- Research on Brazilian grasslands
- Dataset augmentation
- Educational purposes

**Citation:** If you use this tool in your research, please cite our repository.

---
**Note:** Generation may take 30-60 seconds per image depending on available GPU.
First generation may take longer due to model loading (~2-3 minutes).
""")

    return app


# ========================================
# MAIN
# ========================================

if __name__ == "__main__":
    app = create_interface()
    app.queue(max_size=20)  # Enable queue for handling multiple users
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False  # Set to True for temporary public link
    )
