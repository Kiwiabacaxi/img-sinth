"""
Prompt Manager for Brazilian Pasture Image Generation
Contains validated prompts from Colab_A100_GrassGeneration_100imgs.ipynb

Manages prompts for 3 grass species with 3 quality conditions each:
- Brachiaria brizantha (3 conditions)
- Panicum maximum (3 conditions)
- Cynodon dactylon (3 conditions)

Total: 9 validated prompt configurations
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PromptConfig:
    """Configuration for a single prompt"""
    species: str
    condition: str
    positive: str
    negative: str
    display_name: str
    description: str


class PromptManager:
    """
    Manager for validated grass species prompts

    Provides easy access to the 9 validated prompt configurations
    from the production notebook.
    """

    def __init__(self):
        """Initialize with validated prompts"""
        self.prompts = self._load_validated_prompts()

    def _load_validated_prompts(self) -> Dict[str, PromptConfig]:
        """Load the 9 validated prompts from production notebook"""

        prompts = {}

        # ========================================
        # BRACHIARIA BRIZANTHA
        # ========================================

        prompts['brachiaria_saude_otima'] = PromptConfig(
            species='brachiaria',
            condition='saude_otima',
            display_name='Brachiaria - Saúde Ótima',
            description='Pastagem premium com cobertura densa e uniforme',
            positive=(
                "perfect overhead view of prime brachiaria brizantha pasture, "
                "thick vibrant green tropical grass, dense uniform coverage, "
                "wide leaf blades in natural tufts, robust plant structure, "
                "excellent ground coverage, no bare soil visible, "
                "agricultural research photography, natural daylight, "
                "top-down perspective, healthy tropical grassland"
            ),
            negative=(
                "sparse coverage, thin grass, bare patches, yellow grass, "
                "ground level view, side angle, artificial, synthetic, "
                "ornamental lawn, temperate species, flowers, weeds"
            )
        )

        prompts['brachiaria_boa_condicao'] = PromptConfig(
            species='brachiaria',
            condition='boa_condicao',
            display_name='Brachiaria - Boa Condição',
            description='Boa cobertura com variação natural de campo',
            positive=(
                "aerial view of good condition brachiaria pasture, "
                "mostly green grass with natural color variation, "
                "good coverage with minor irregular patches, "
                "wide leaf tropical grass showing normal field variation, "
                "scientific documentation, natural lighting, "
                "overhead perspective, realistic pasture condition"
            ),
            negative=(
                "severely damaged, mostly bare soil, dying grass, "
                "ground perspective, ornamental setting, artificial, "
                "temperate grass, decorative lawn, flowers"
            )
        )

        prompts['brachiaria_estresse_moderado'] = PromptConfig(
            species='brachiaria',
            condition='estresse_moderado',
            display_name='Brachiaria - Estresse Moderado',
            description='Pastagem sob estresse com densidade irregular',
            positive=(
                "top-down view of brachiaria pasture under moderate stress, "
                "mixed green and lighter colored grass areas, "
                "uneven plant density, some small bare soil spots visible, "
                "tropical grass showing stress but still recognizable, "
                "natural variation in coverage, field research documentation, "
                "realistic pasture with environmental stress"
            ),
            negative=(
                "completely healthy, uniform green, perfect coverage, "
                "ground level view, decorative grass, artificial, "
                "abstract patterns, unrecognizable vegetation, flowers"
            )
        )

        # ========================================
        # PANICUM MAXIMUM
        # ========================================

        prompts['panicum_vigor_excelente'] = PromptConfig(
            species='panicum',
            condition='vigor_excelente',
            display_name='Panicum - Vigor Excelente',
            description='Capim vigoroso com crescimento robusto',
            positive=(
                "overhead view of vigorous panicum maximum pasture, "
                "tall robust green tropical grass, wide leaf blades, "
                "dense natural clumping pattern, excellent coverage, "
                "healthy upright growth, thick stems visible, "
                "research quality photography, natural lighting, "
                "top-down agricultural perspective"
            ),
            negative=(
                "short grass, thin blades, sparse coverage, ground view, "
                "artificial, ornamental, temperate species, flowers, "
                "decorative lawn, synthetic"
            )
        )

        prompts['panicum_crescimento_adequado'] = PromptConfig(
            species='panicum',
            condition='crescimento_adequado',
            display_name='Panicum - Crescimento Adequado',
            description='Crescimento adequado com variação natural',
            positive=(
                "aerial view of adequate panicum grass field, "
                "mostly green tall grass with natural variation, "
                "good but not perfect coverage, mixed growth vigor, "
                "large tropical grass with normal field irregularities, "
                "scientific documentation, top-down perspective, "
                "realistic pasture conditions"
            ),
            negative=(
                "severely stressed, mostly bare, dying vegetation, "
                "ground perspective, decorative setting, artificial, "
                "ornamental lawn, flowers, synthetic"
            )
        )

        prompts['panicum_vigor_declinio'] = PromptConfig(
            species='panicum',
            condition='vigor_declinio',
            display_name='Panicum - Vigor em Declínio',
            description='Pastagem com vigor reduzido mas estrutura mantida',
            positive=(
                "overhead documentation of declining panicum pasture, "
                "tall grass with mixed green and pale areas, "
                "reduced plant density, some bare patches, "
                "tropical grass showing stress but maintaining structure, "
                "natural field conditions, research photography, "
                "aerial agricultural documentation"
            ),
            negative=(
                "perfect health, uniform coverage, decorative lawn, "
                "ground view, abstract patterns, unrecognizable, "
                "artificial, ornamental, flowers"
            )
        )

        # ========================================
        # CYNODON DACTYLON
        # ========================================

        prompts['cynodon_condicao_premium'] = PromptConfig(
            species='cynodon',
            condition='condicao_premium',
            display_name='Cynodon - Condição Premium',
            description='Cobertura tipo carpete, densa e uniforme',
            positive=(
                "perfect overhead view of premium cynodon dactylon, "
                "dense carpet-like grass coverage, uniform bright green, "
                "fine textured stoloniferous mat, excellent ground coverage, "
                "tight formation, no visible soil, research quality, "
                "natural lighting, top-down agricultural documentation, "
                "professional pasture photography"
            ),
            negative=(
                "sparse coverage, bare patches, coarse texture, "
                "ground level view, artificial turf, ornamental, "
                "decorative lawn, flowers, synthetic"
            )
        )

        prompts['cynodon_qualidade_padrao'] = PromptConfig(
            species='cynodon',
            condition='qualidade_padrao',
            display_name='Cynodon - Qualidade Padrão',
            description='Boa cobertura com áreas finas menores',
            positive=(
                "aerial view of standard quality cynodon pasture, "
                "good carpet coverage with minor thin areas, "
                "mostly uniform green with natural color variation, "
                "stoloniferous grass with adequate density, "
                "scientific field documentation, overhead perspective, "
                "realistic pasture conditions"
            ),
            negative=(
                "severely thin, mostly bare soil, dying grass, "
                "ground view, decorative setting, artificial, "
                "ornamental turf, flowers, synthetic"
            )
        )

        prompts['cynodon_cobertura_rarefeita'] = PromptConfig(
            species='cynodon',
            condition='cobertura_rarefeita',
            display_name='Cynodon - Cobertura Rarefeita',
            description='Cobertura em declínio com solo visível',
            positive=(
                "top-down view of cynodon with thinning coverage, "
                "patchy grass areas with visible thin spots, "
                "mixed density stoloniferous growth, some soil showing, "
                "declining but still recognizable cynodon pasture, "
                "natural field conditions, research documentation, "
                "aerial agricultural survey"
            ),
            negative=(
                "thick perfect carpet, uniform coverage, decorative turf, "
                "ground perspective, abstract patterns, unrecognizable, "
                "artificial, ornamental, flowers"
            )
        )

        return prompts

    def get_prompt(self, key: str) -> Optional[PromptConfig]:
        """
        Get a specific prompt configuration

        Args:
            key: Prompt key (e.g., 'brachiaria_saude_otima')

        Returns:
            PromptConfig or None if not found
        """
        return self.prompts.get(key)

    def get_species_prompts(self, species: str) -> List[PromptConfig]:
        """
        Get all prompts for a specific species

        Args:
            species: 'brachiaria', 'panicum', or 'cynodon'

        Returns:
            List of PromptConfig for that species
        """
        return [
            config for config in self.prompts.values()
            if config.species == species
        ]

    def get_all_species(self) -> List[str]:
        """Get list of all available species"""
        return ['brachiaria', 'panicum', 'cynodon']

    def get_species_display_name(self, species: str) -> str:
        """Get display name for species"""
        names = {
            'brachiaria': 'Brachiaria brizantha',
            'panicum': 'Panicum maximum',
            'cynodon': 'Cynodon dactylon'
        }
        return names.get(species, species)

    def get_conditions_for_species(self, species: str) -> List[str]:
        """Get all condition keys for a species"""
        prompts = self.get_species_prompts(species)
        return [p.condition for p in prompts]

    def list_all_prompts(self) -> List[Tuple[str, str]]:
        """
        List all available prompts

        Returns:
            List of (key, display_name) tuples
        """
        return [
            (key, config.display_name)
            for key, config in self.prompts.items()
        ]

    def get_prompt_by_species_condition(
        self,
        species: str,
        condition: str
    ) -> Optional[PromptConfig]:
        """
        Get prompt by species and condition

        Args:
            species: 'brachiaria', 'panicum', or 'cynodon'
            condition: Condition key (e.g., 'saude_otima')

        Returns:
            PromptConfig or None
        """
        key = f"{species}_{condition}"
        return self.get_prompt(key)

    def create_prompt_variations(self, base_prompt: str) -> List[str]:
        """
        Create variations of a base prompt for diversity

        Args:
            base_prompt: Original prompt

        Returns:
            List of 4 prompt variations
        """
        return [
            base_prompt,
            base_prompt + ", natural field variation",
            base_prompt + ", agricultural documentation",
            base_prompt + ", scientific photography"
        ]


# Example usage
if __name__ == "__main__":
    manager = PromptManager()

    print("📋 Available prompts:")
    for key, display_name in manager.list_all_prompts():
        print(f"  - {display_name} ({key})")

    print(f"\n🌱 Species: {manager.get_all_species()}")

    # Get a specific prompt
    prompt = manager.get_prompt('brachiaria_saude_otima')
    if prompt:
        print(f"\n📝 Example prompt: {prompt.display_name}")
        print(f"Positive: {prompt.positive[:80]}...")
        print(f"Negative: {prompt.negative[:80]}...")
