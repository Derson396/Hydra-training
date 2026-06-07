nohup python -u main.py new -d ./coco -e 500 -b 16 --size 256 --message 64 --block-size 32 --block-context 8 --noise 'crop((0.4,0.55),(0.4,0.55))+quant()' --name hydra_crop_quantization &
sleep 1
tail -f nohup.out
