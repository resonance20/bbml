from bbml.core.foundation import Foundation


class FluxFoundationImage:
    """
    Wrapper for image generation benchmarks (e.g., FID, CLIP score, IS)

    Similar to GPT2FoundationLM for language model evaluation,
    this wrapper provides utilities for evaluating Flux image generation.
    """

    def __init__(self, foundation: Foundation):
        self.foundation = foundation

    def generate_from_prompts(self, prompts: list[str], **kwargs):
        """
        Generate images from a list of prompts

        Args:
            prompts: list of text prompts
            **kwargs: additional arguments for FluxInput (num_inference_steps, seed, etc.)

        Returns:
            list of PIL.Image.Image objects
        """
        images = []
        for prompt in prompts:
            flux_input = self.foundation.input_model(prompt=prompt, **kwargs)
            output = self.foundation.run(flux_input)
            images.extend(output.images)
        return images
