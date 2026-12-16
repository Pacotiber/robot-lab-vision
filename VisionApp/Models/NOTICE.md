# PointNet40

The app includes a Core ML conversion of the pretrained [DavidHanSZ/pointnet-modelnet40 checkpoint](https://huggingface.co/DavidHanSZ/pointnet-modelnet40/tree/9860511f0f11ed0cc69476a594daff56aad01bdd). The model card identifies the license as MIT. The original PyTorch weights have SHA-256 `2a36cb6b2d38d116d0c61526be2ef01295c239e1c66e2e7df4e3c630d35bf7f0`. Conversion uses the existing weights in FP16 with softmax over the 40 class logits. The original training data is not included. See [PointNet, Qi et al.](https://arxiv.org/abs/1612.00593).

## MIT License

Copyright (c) DavidHanSZ

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
