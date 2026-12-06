# lfd-images

AI image generation for the Learn from Data apps, on top of `lfd-llm`. See [../SPEC.md](../SPEC.md).

```python
from lfd_images import Shape, generate_image

CARD = Shape(aspect=(3, 4), max_width=768, max_height=1024)
image = generate_image(get_llm(), prompt, feature="dinosaur_image", shape=CARD, attempts=3)
media.put(key, image.data, content_type="image/png")
```
