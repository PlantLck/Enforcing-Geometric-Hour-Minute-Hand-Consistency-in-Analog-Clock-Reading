# Model weights

Released checkpoints of It's About Time (Yang, Xie, Zisserman, CVPR 2022):

- `full+++.pth` (100,250,049 bytes): ResNet-50 time classifier
- `full+++_st.pth` (94,414,401 bytes): spatial transformer (alignment) network

Download them with `cd src && python download_data.py --weights`. The script fetches them from
https://github.com/charigyang/itsabouttime/tree/main/models and checks their sizes.
