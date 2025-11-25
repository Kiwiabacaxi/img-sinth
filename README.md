# 🌱 Brazilian Pasture Synthetic Image Generator

Sistema completo de geração de imagens sintéticas de pastagens brasileiras usando **Stable Diffusion**, otimizado para treinamento de modelos **YOLOv8/v9** em detecção de plantas invasoras e análise de qualidade de pastagens.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kiwiabacaxi/img-sinth)

---

## 🌐 **NOVO: Web App Gradio Disponível!**

Agora você pode gerar imagens sintéticas através de uma **interface web interativa**!

### 🚀 3 Formas de Usar:

#### 1️⃣ **App Web Online (Hugging Face Spaces)** ⭐ RECOMENDADO
- ✅ **GRATUITO** com Zero GPU (T4)
- ✅ Acessível 24/7 de qualquer lugar
- ✅ Sem instalação necessária
- 📍 **Como usar:** Veja [`apps/gradio-space/DEPLOY.md`](apps/gradio-space/DEPLOY.md)

#### 2️⃣ **Testar no Colab (5 minutos)**
- ✅ Teste rápido antes de fazer deploy
- ✅ Link público temporário (*.gradio.live)
- ✅ Usa GPU do Colab
- 📍 **Notebook:** [`notebooks/apps/Colab_Gradio_App_Test.ipynb`](notebooks/apps/Colab_Gradio_App_Test.ipynb)
- 📍 **Quick Start:** [`apps/gradio-space/QUICKSTART.md`](apps/gradio-space/QUICKSTART.md)

#### 3️⃣ **Notebook Validado de Produção**
- ✅ Geração em massa (900+ imagens)
- ✅ Usado em apresentações reais
- ✅ Batch processing otimizado
- 📍 **Notebook:** [`notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb`](notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb)

### 🎨 Features do App Web:
- **3 espécies de gramíneas** (Brachiaria, Panicum, Cynodon)
- **9 condições validadas** (excelente → boa → estresse)
- **Batch generation** (1-10 imagens)
- **Prompts customizados** ou validados
- **Controle de seed** para reprodutibilidade
- **Export de metadata** (JSON)

**📖 Documentação completa:** [`claude.md`](claude.md) | [`docs/roadmap.md`](docs/roadmap.md)

---

## 🎯 Objetivos

- **Detecção de plantas invasoras** em pastagens brasileiras
- **Segmentação de qualidade** de pastagens (boa/moderada/degradada) 
- **Classificação de espécies** de gramíneas nativas
- **Performance superior a mAP 0.85** baseado em estudos científicos

## 📚 Fundamentação Científica

Baseado nos estudos:
- **Moreno et al. (2023)**: mAP 0.91 com imagens sintéticas, mAP 0.99 com dados mistos
- **Chen et al. (2025)**: Review abrangente de Stable Diffusion na agricultura
- **Deng et al. (2025)**: ControlNet + YOLOv8 com FID score 0.98

## 🚀 Início Rápido

### Opção 1: App Web Gradio (Mais Fácil) ⭐

**Testar no Colab (5 minutos):**
```
1. Abra: notebooks/apps/Colab_Gradio_App_Test.ipynb
2. Runtime → Run all
3. Faça login no Hugging Face quando solicitado
4. Aguarde ~3 min (carregamento do modelo)
5. Use o link público gerado (*.gradio.live)
```

**Deploy no HF Spaces (15 minutos):**
```
1. Crie Space em: https://huggingface.co/new-space
2. Upload arquivos de: apps/gradio-space/
3. Configure HF_TOKEN nos secrets
4. Upgrade para Zero GPU (gratuito)
5. Acesse seu app online 24/7!
```

📖 **Guia completo:** [`apps/gradio-space/DEPLOY.md`](apps/gradio-space/DEPLOY.md)

### Opção 2: Notebook de Produção Validado

**Geração em Massa (900 imagens):**
```
1. Abra: notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb
2. Execute células na ordem
3. Aguarde ~20 minutos (A100) ou ~40 min (T4)
4. Imagens salvas automaticamente no Google Drive
```

✅ **Este notebook foi usado em produção** e gerou imagens para apresentações reais.

### Opção 3: Pipeline Programático (Avançado)

⚠️ **Nota:** Código modular em `src/` não foi totalmente testado. Use notebooks acima para produção.

```bash
# Clone do repositório
!git clone https://github.com/Kiwiabacaxi/img-sinth.git
%cd img-sinth

# Configuração automática
!python setup_colab.py

# Verificação de GPU
import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name()}")
```

```python
from src.pipeline import BrazilianPasturePipeline

# Configurar pipeline
pipeline = BrazilianPasturePipeline(
    model_name='stabilityai/stable-diffusion-xl-base-1.0',
    use_controlnet=True,
    output_dir='/content/outputs'
)

# Gerar dataset
dataset = pipeline.generate_dataset(
    num_images=5000,
    biomes=['cerrado', 'mata_atlantica'],
    seasons=['seca', 'chuvas'],
    quality_threshold=0.8
)

# Treinar YOLO
model = pipeline.train_yolo(
    dataset_path=dataset,
    model_type='detection',
    epochs=100
)
```

## 📁 Estrutura do Projeto

```
img-sinth/
├── apps/                           # 🌐 NOVO - Aplicações Web
│   └── gradio-space/               # App Gradio para HF Spaces
│       ├── app.py                  # Interface Gradio completa
│       ├── core_pipeline.py        # Pipeline SD 3.5/SDXL
│       ├── prompt_manager.py       # Gerenciador de prompts
│       ├── requirements.txt        # Dependências
│       ├── README.md               # Docs do Space
│       ├── DEPLOY.md               # Guia de deploy completo
│       └── QUICKSTART.md           # Quick start 5min
│
├── notebooks/
│   ├── apps/                       # 🌐 NOVO - Notebooks de apps
│   │   └── Colab_Gradio_App_Test.ipynb  # Testar app no Colab
│   ├── generation/                 # ✅ Notebooks validados
│   │   └── Colab_A100_GrassGeneration_100imgs.ipynb  # PRODUÇÃO
│   ├── old/                        # Notebooks legados (backup)
│   └── [outros notebooks...]
│
├── src/                            # ⚠️ Código modular (não testado)
│   ├── diffusion/                  # Pipeline Stable Diffusion
│   ├── dataset/                    # Geração e formatação
│   └── training/                   # Treinamento YOLO
│
├── configs/                        # Configurações YAML
│   ├── model_configs.yaml          # Configs YOLO completas
│   ├── generation/                 # Configs de geração
│   └── prompts/                    # Templates de prompts
│
├── docs/                           # 📚 Documentação
│   ├── roadmap.md                  # 🌐 NOVO - Roadmap completo
│   └── [outras docs...]
│
├── claude.md                       # 🌐 NOVO - Review completo do projeto
├── README.md                       # Este arquivo
└── requirements.txt                # Dependências principais
```

**Legenda:**
- 🌐 **NOVO** - Criado recentemente (App Gradio + Docs)
- ✅ **VALIDADO** - Testado e funcionando em produção
- ⚠️ **NÃO TESTADO** - Código modular precisa validação

## 🇧🇷 Especificações Brasileiras

### Biomas Suportados
- **Cerrado**: Brachiaria brizantha, solo latossolo, 0-25° inclinação
- **Mata Atlântica**: Brachiaria decumbens, argissolo/cambissolo, 5-45°
- **Pampa**: Gramíneas nativas, planossolos, relevo suave

### Plantas Invasoras Detectadas
- **Capim-gordura** (Melinis minutiflora): 5-30% cobertura
- **Carqueja** (Baccharis trimera): 2-20% cobertura  
- **Samambaia** (Pteridium aquilinum): 10-25% cobertura

### Condições Sazonais
- **Estação Seca** (Mai-Set): Gramíneas douradas, solo exposto 30-70%
- **Estação Chuvosa** (Out-Abr): Gramíneas verdes, cobertura 85-100%

## 🛠️ Stack Tecnológica

### Principais Dependências
```
diffusers==0.24.0          # Stable Diffusion
ultralytics==8.0.206       # YOLOv8/v9
controlnet-aux==0.4.0       # ControlNet
transformers==4.36.0        # Text encoders
```

### Requisitos de Sistema
- **Google Colab** (GPU T4/V100 recomendado)
- **Python 3.8+**
- **PyTorch 2.0+** com CUDA
- **Memória GPU**: Mínimo 8GB, ideal 16GB+

## 📊 Performance Esperada

| Métrica | Target | Baseline (Estudos) |
|---------|--------|-------------------|
| mAP@0.5 | ≥0.85 | 0.91 (Moreno et al.) |
| mAP@0.5:0.95 | ≥0.75 | 0.78 (Deng et al.) |
| FID Score | ≤1.0 | 0.98 (Deng et al.) |
| Inference Time | ≤15ms | 10.2ms (YOLOv8l) |

## 📚 Documentação

### 🌐 Documentação do App Gradio (NOVO)
- **[Quick Start](apps/gradio-space/QUICKSTART.md)**: Começar em 5 minutos
- **[Deploy Guide](apps/gradio-space/DEPLOY.md)**: Deploy completo no HF Spaces
- **[App README](apps/gradio-space/README.md)**: Documentação do Space

### 📖 Documentação Geral
- **[Claude Context](claude.md)**: Review completo do projeto para IA
- **[Roadmap](docs/roadmap.md)**: Plano de evolução (6 fases)
- **[Getting Started](docs/getting-started/quick-start.md)**: Início rápido
- **[Installation](docs/getting-started/installation.md)**: Instalação detalhada

### 📝 Documentação Técnica
- **[CHANGELOG](docs/CHANGELOG.md)**: Histórico de versões
- **[Setup Guide](docs/setup.md)**: Configuração detalhada
- **[API Reference](docs/api.md)**: Documentação da API
- **[Prompt Engineering](docs/prompts.md)**: Guia de prompts
- **[Training Guide](docs/training.md)**: Treinamento YOLO
- **[Troubleshooting](docs/troubleshooting.md)**: Solução de problemas

## 🏆 Resultados Esperados

### Dataset Sintético
- ✅ 50.000+ imagens (1024x1024)
- ✅ Anotações YOLO automáticas
- ✅ Splits organizados (70/20/10)
- ✅ Metadados completos

### Modelos Treinados
- ✅ YOLOv8l detecção (invasoras)
- ✅ YOLOv8l segmentação (qualidade)
- ✅ Performance ≥85% dos benchmarks
- ✅ Otimização para edge deployment

## 🤝 Contribuição

1. Fork o repositório
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📝 Licença

MIT License - veja [LICENSE](LICENSE) para detalhes.

## 📞 Suporte

- **Issues**: [GitHub Issues](https://github.com/Kiwiabacaxi/img-sinth/issues)
- **Discussões**: [GitHub Discussions](https://github.com/Kiwiabacaxi/img-sinth/discussions)
- **Email**: [seu-email@exemplo.com](mailto:seu-email@exemplo.com)

## 🙏 Agradecimentos

Baseado nas pesquisas de:
- Moreno et al. (2023) - Synthetic image generation for weed detection
- Chen et al. (2025) - Stable Diffusion in agriculture review
- Deng et al. (2025) - ControlNet for agricultural applications

---

**🌱 Desenvolvido para agricultura de precisão brasileira - Transformando pastagens com IA**