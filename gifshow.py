import imageio
from PIL import Image, ImageEnhance, ImageDraw, ImageFont
import os

def add_text_to_frame(img, text):
    # 创建一个可以在图片上绘制的对象
    draw = ImageDraw.Draw(img)
    
    # 设置文本字体和大小（如果需要调整字体大小，可以调整 `font`）
    font = ImageFont.load_default()  # 使用默认字体
    bbox = draw.textbbox((0, 0), text, font=font,font_size=50)  # 获取文本的边界框 (左上角和右下角)
    
    # 计算文本位置，将其放在图片的底部中央
    text_width = bbox[2] - bbox[0]  # 宽度
    text_height = bbox[3] - bbox[1]  # 高度
    width, height = img.size
    position = ((width - text_width) // 2, height - text_height - 20)  # 10是距离底部的偏移量
    
    # 在图像上添加文本
    draw.text(position, text, font=font, fill="white",font_size=50)
    
    return img

def create_gif_from_images(image_files, output_gif_path, fps=1):
    images = []
    for idx, file in enumerate(image_files):
        img = Image.open(file)
        frame_number = f"True_Image_Frame_{idx + 1}"  # 显示类似 "gt1", "gt2" 等
        img_with_text = add_text_to_frame(img, frame_number)  # 给每一帧加上序号文本
        images.append(img_with_text)
    
    # 保存GIF，使用 fps 设置每秒显示一帧
    imageio.mimsave(output_gif_path, images, fps=fps)

def create_gif_with_darkened_gt(gt_files, pd_files, output_gif_path, fps=1):
    images = []
    
    # 处理 gt1-gt9 图像，变暗
    for idx, file in enumerate(gt_files):
        img = Image.open(file)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(0.5)  # 通过设置亮度因子来变暗
        frame_number = f"True_Image_Frame_{idx + 1}"  # 显示类似 "gt1", "gt2" 等
        img_with_text = add_text_to_frame(img, frame_number)  # 给每一帧加上序号文本
        images.append(img_with_text)
    
    # 处理 pd10-pd29 图像，正常显示
    for idx, file in enumerate(pd_files):
        img = Image.open(file)
        frame_number = f"Generated_Image_Frame_{10 + idx}"  # 显示类似 "pd10", "pd11" 等
        img_with_text = add_text_to_frame(img, frame_number)  # 给每一帧加上序号文本
        images.append(img_with_text)
    
    # 保存GIF，使用 fps 设置每秒显示一帧
    imageio.mimsave(output_gif_path, images, fps=fps)

id = 'mrms'
# 文件路径配置
folder_path = f'results/MRMS/{id}/2'  # 替换成实际存放图片的路径
gt_files = [os.path.join(folder_path, f'True_Image_Frame_{i}.png') for i in range(1, 30)]  # gt1.png到gt29.png
pd_files = [os.path.join(folder_path, f'Generated_Image_Frame_{i}.png') for i in range(10, 30)]  # pd10.png到pd29.png
os.makedirs(f'gif/{id}', exist_ok=True)  # 确保 gif 目录存在
# 生成两个GIF
create_gif_from_images(gt_files, f'gif/{id}/{id}_True_Image_Frame.gif',fps=2)  # 生成 gt1-gt29.gif
create_gif_with_darkened_gt(gt_files[:9], pd_files, f'gif/{id}/{id}_mix.gif',fps=2)  # 生成 gt1-9 和 pd10-29.gif
