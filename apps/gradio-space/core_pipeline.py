"""
Core Pipeline for Brazilian Pasture Synthetic Image Generation
Extracted from validated Colab notebook: Colab_A100_GrassGeneration_100imgs.ipynb

This module encapsulates the Stable Diffusion pipeline with:
- SD 3.5 Medium (primary) with SDXL fallback
- A100/V100/T4 optimizations
- Memory management
- Reproducible generation with seeds
"""

import torch
import gc
import random
from typing import List, Optional, Tuple, Dict, Any
from PIL import Image
from datetime import datetime

try:
    from diffusers import StableDiffusion3Pipeline, StableDiffusionXLPipeline
except ImportError:
    print("⚠️ diffusers not installed. Install with: pip install diffusers")
    StableDiffusion3Pipeline = None
    StableDiffusionXLPipeline = None


class GrassImageGenerator:
    """
    Brazilian Pasture Synthetic Image Generator

    Uses Stable Diffusion 3.5 Medium (or SDXL fallback) to generate
    realistic overhead images of Brazilian pasture species.

    Features:
    - Automatic GPU detection and optimization
    - Memory-efficient generation
    - Reproducible with seeds
    - Fallback support for robustness
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-3.5-medium",
        device: Optional[str] = None,
        enable_optimizations: bool = True,
        hf_token: Optional[str] = None
    ):
        """
        Initialize the generator

        Args:
            model_id: Model identifier (SD 3.5 Medium or SDXL)
            device: Device to use (cuda/cpu). Auto-detected if None
            enable_optimizations: Enable xformers and attention slicing
            hf_token: Hugging Face token (required for SD 3.5 Medium)
        """
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_optimizations = enable_optimizations
        self.hf_token = hf_token
        self.pipe = None
        self.model_type = None  # Will be 'sd35' or 'sdxl'

    def load_model(self) -> bool:
        """
        Load Stable Diffusion model with fallback

        Returns:
            bool: True if successful, False otherwise
        """
        print(f"🔄 Loading model: {self.model_id}")
        print(f"🖥️  Device: {self.device}")

        if self.device == "cuda":
            print(f"📊 GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        # Try loading SD 3.5 Medium first
        if "stable-diffusion-3" in self.model_id:
            try:
                print("🔑 Attempting to load SD 3.5 Medium (requires HF token)...")
                self.pipe = StableDiffusion3Pipeline.from_pretrained(
                    self.model_id,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    use_safetensors=True,
                    token=self.hf_token
                )
                self.model_type = 'sd35'
                print(f"✅ Successfully loaded {self.model_id}")

            except Exception as e:
                print(f"❌ Failed to load SD 3.5 Medium: {e}")
                print("🔄 Falling back to SDXL...")
                return self._load_sdxl_fallback()

        # If SDXL was requested directly
        elif "sdxl" in self.model_id.lower():
            return self._load_sdxl_fallback()

        else:
            print(f"❌ Unknown model ID: {self.model_id}")
            return False

        # Move to device
        if self.device == "cuda":
            self.pipe = self.pipe.to("cuda")

            # Apply optimizations
            if self.enable_optimizations:
                self._apply_optimizations()

        return True

    def _load_sdxl_fallback(self) -> bool:
        """Load SDXL as fallback model"""
        try:
            fallback_model = "stabilityai/stable-diffusion-xl-base-1.0"
            print(f"📦 Loading fallback model: {fallback_model}")

            self.pipe = StableDiffusionXLPipeline.from_pretrained(
                fallback_model,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                use_safetensors=True
            )
            self.model_type = 'sdxl'
            self.model_id = fallback_model
            print(f"✅ Successfully loaded {fallback_model}")

            # Move to device
            if self.device == "cuda":
                self.pipe = self.pipe.to("cuda")

                # Apply optimizations
                if self.enable_optimizations:
                    self._apply_optimizations()

            return True

        except Exception as e:
            print(f"❌ Failed to load SDXL fallback: {e}")
            return False

    def _apply_optimizations(self):
        """Apply GPU-specific optimizations"""
        try:
            # Attention slicing for memory efficiency
            self.pipe.enable_attention_slicing()
            print("✓ Attention slicing enabled")

            # Try xformers (best for A100/V100)
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print("✓ XFormers memory efficient attention enabled")
            except Exception as e:
                print(f"⚠️ XFormers not available: {e}")

            # TF32 for A100
            if torch.cuda.is_available():
                if "A100" in torch.cuda.get_device_name(0):
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    print("✓ A100 TF32 optimizations enabled")

        except Exception as e:
            print(f"⚠️ Optimization warning: {e}")

    def generate_image(
        self,
        positive_prompt: str,
        negative_prompt: str = "",
        guidance_scale: float = 5.5,
        num_steps: int = 30,
        seed: Optional[int] = None,
        height: int = 1024,
        width: int = 1024
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Generate a single image

        Args:
            positive_prompt: Description of desired image
            negative_prompt: Elements to avoid
            guidance_scale: How closely to follow prompt (4.5-7.0)
            num_steps: Number of denoising steps (20-40)
            seed: Random seed for reproducibility
            height: Image height in pixels
            width: Image width in pixels

        Returns:
            Tuple of (image, metadata)
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Generate or use provided seed
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        # Create generator
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)

        # Generate image
        with torch.inference_mode():
            result = self.pipe(
                prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator
            )
            image = result.images[0]

        # Metadata
        metadata = {
            'seed': seed,
            'guidance_scale': guidance_scale,
            'num_steps': num_steps,
            'height': height,
            'width': width,
            'model': self.model_id,
            'model_type': self.model_type,
            'timestamp': datetime.now().isoformat()
        }

        return image, metadata

    def batch_generate(
        self,
        positive_prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        guidance_scale_range: Tuple[float, float] = (4.5, 7.0),
        steps_range: Tuple[int, int] = (28, 35),
        height: int = 1024,
        width: int = 1024,
        prompt_variations: Optional[List[str]] = None
    ) -> List[Tuple[Image.Image, Dict[str, Any]]]:
        """
        Generate multiple images with parameter variation

        Args:
            positive_prompt: Base prompt
            negative_prompt: Elements to avoid
            num_images: Number of images to generate
            guidance_scale_range: (min, max) for random guidance
            steps_range: (min, max) for random steps
            height: Image height
            width: Image width
            prompt_variations: Optional list of prompt variations

        Returns:
            List of (image, metadata) tuples
        """
        results = []

        # Default prompt variations
        if prompt_variations is None:
            prompt_variations = [
                positive_prompt,
                positive_prompt + ", natural field variation",
                positive_prompt + ", agricultural documentation",
                positive_prompt + ", scientific photography"
            ]

        for i in range(num_images):
            # Random parameters for variety
            guidance = random.uniform(*guidance_scale_range)
            steps = random.randint(*steps_range)
            selected_prompt = random.choice(prompt_variations)

            # Generate
            image, metadata = self.generate_image(
                positive_prompt=selected_prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance,
                num_steps=steps,
                height=height,
                width=width
            )

            metadata['batch_index'] = i
            metadata['total_in_batch'] = num_images

            results.append((image, metadata))

            # Periodic cleanup
            if (i + 1) % 5 == 0:
                self.cleanup_memory()

        return results

    def cleanup_memory(self):
        """Clean up GPU memory"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage"""
        if not torch.cuda.is_available():
            return {"device": "cpu", "memory_used_gb": 0, "memory_total_gb": 0}

        return {
            "device": torch.cuda.get_device_name(0),
            "memory_used_gb": torch.cuda.memory_allocated() / 1024**3,
            "memory_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
            "memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3
        }

    def __del__(self):
        """Cleanup on deletion"""
        self.cleanup_memory()


# Example usage
if __name__ == "__main__":
    # Initialize generator
    generator = GrassImageGenerator(
        model_id="stabilityai/stable-diffusion-3.5-medium"
    )

    # Load model
    if generator.load_model():
        # Generate a test image
        positive = "perfect overhead view of prime brachiaria brizantha pasture, thick vibrant green tropical grass"
        negative = "sparse coverage, thin grass, artificial, synthetic"

        image, metadata = generator.generate_image(
            positive_prompt=positive,
            negative_prompt=negative
        )

        print(f"✅ Generated image with seed: {metadata['seed']}")
        print(f"📊 Metadata: {metadata}")

        # Save
        image.save("test_generation.png")
        print("💾 Saved to test_generation.png")
