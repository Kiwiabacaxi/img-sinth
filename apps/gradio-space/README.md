---
title: Brazilian Pasture Synthetic Image Generator
emoji: 🌱
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# 🌱 Brazilian Pasture Synthetic Image Generator

Generate realistic synthetic images of Brazilian pasture species using **Stable Diffusion 3.5 Medium**.

## 🎯 Features

- ✅ **3 Grass Species:**
  - Brachiaria brizantha
  - Panicum maximum
  - Cynodon dactylon

- ✅ **9 Validated Quality Conditions:**
  - Each species has 3 quality levels (excellent → good → stressed)

- ✅ **High Quality Generation:**
  - 1024x1024 resolution
  - Stable Diffusion 3.5 Medium
  - Reproducible with seeds

- ✅ **Batch Processing:**
  - Generate 1-10 images at once
  - Configurable parameters

## 🚀 How to Use

1. **Select Species:** Choose from Brachiaria, Panicum, or Cynodon
2. **Select Condition:** Pick the pasture quality level
3. **Configure Parameters:**
   - Number of images (1-10)
   - Guidance scale (4.5-7.0 recommended)
   - Inference steps (28-35 recommended)
4. **Click Generate:** Wait 30-60 seconds per image
5. **Download Results:** Images and metadata available

## 🔧 Advanced Options

- **Custom Prompts:** Override validated prompts with your own
- **Seed Control:** Use specific seeds for reproducibility
- **Parameter Tuning:** Adjust guidance and steps for quality

## 📊 Use Cases

- **YOLO Training:** Generate synthetic datasets for pasture detection models
- **Research:** Study Brazilian grassland species variations
- **Education:** Visualize different pasture conditions
- **Data Augmentation:** Expand existing datasets

## ⚙️ Technical Details

**Model:** [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)

**Prompts:** Based on validated production notebook that generated 900+ images for scientific research

**Hardware Requirements:**
- Recommended: GPU with 16GB+ VRAM (T4, V100, A100)
- Minimum: CPU (very slow, 5-10 minutes per image)

## 📚 Repository

Full source code and documentation: [github.com/Kiwiabacaxi/img-sinth](https://github.com/Kiwiabacaxi/img-sinth)

## 🎓 Citation

If you use this tool in your research, please cite:

```bibtex
@software{brazilian_pasture_generator,
  title={Brazilian Pasture Synthetic Image Generator},
  author={Kiwiabacaxi},
  year={2024},
  url={https://github.com/Kiwiabacaxi/img-sinth}
}
```

## 📝 License

MIT License - See repository for details

## ⚠️ Important Notes

- **First Generation:** May take 2-3 minutes due to model loading
- **Subsequent Generations:** 30-60 seconds per image
- **HF Token:** SD 3.5 Medium requires authentication (configured in Space secrets)
- **Fallback:** Automatically uses SDXL if SD 3.5 fails

## 🐛 Issues & Support

Report issues on [GitHub Issues](https://github.com/Kiwiabacaxi/img-sinth/issues)

---

**Built with:** Gradio, Diffusers, Stable Diffusion 3.5 Medium

**Deployed on:** Hugging Face Spaces
