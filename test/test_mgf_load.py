from matchms.importing import load_from_mgf

# 测试MGF文件加载
def test_mgf_load(file_path):
    print(f"测试加载MGF文件: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            spectra = []
            for i, spectrum in enumerate(load_from_mgf(f)):
                if spectrum is None:
                    print(f"警告: 第{i+1}个谱图解析为None")
                else:
                    spectra.append(spectrum)
                if i % 1000 == 0:
                    print(f"已解析 {i+1} 个谱图")
            print(f"加载完成，共解析 {len(spectra)} 个谱图")
    except Exception as e:
        print(f"错误: {e}")

# 测试step6生成的MGF文件
test_mgf_load("E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_analysis.mgf")
