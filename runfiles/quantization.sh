nohup python -u main.py new -d ./coco -e 500 -b 16 --size 256 --message 64 --block-size 32 --block-context 8 --noise 'quant()' --name hydra_quantization &
sleep 1
tail -f nohup.out
