nohup python -u main.py new -d ./coco -e 500 -b 16 --size 256 --message 64 --block-size 32 --block-context 8 --noise "crop((0.4,0.55),(0.4,0.55))+cropout((0.25,0.35),(0.25,0.35))+dropout(0.25,0.35)+resize(0.4,0.6)+jpeg()" --name hydra_combined_noise &
sleep 1
tail -f nohup.out
