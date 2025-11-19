import os
from PIL import Image
# 图像拉伸
def resize_images_in_folder(folder_path, target_size=(512, 512)):
    for root, dirs, files in os.walk(folder_path):
        for file_name in files:
            if file_name.lower().endswith(('jpg', 'jpeg', 'png')):
                file_path = os.path.join(root, file_name)
                
                try:
                    with Image.open(file_path) as img:
                        # 直接拉伸图片到目标大小
                        img_resized = img.resize(target_size)
                        
                        img_resized.save(file_path)
                        print(f"已将图片 {file_name} 调整为 {target_size} 大小")
                except Exception as e:
                    print(f"处理 {file_name} 时出错: {e}")
    
    print("所有图片的大小调整完成。")

# 使用示例
folder_path = 'D:\\Code\\Nowcastnet_backup\\data\\dataset\\JS'  # 替换为你的文件夹路径
resize_images_in_folder(folder_path)
