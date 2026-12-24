import re  # 导入正则表达式模块，用于按标点规则搜索和切分文本
from typing import List, Optional, Any  # 导入类型注解：列表、可选类型、任意类型
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 导入 LangChain 的递归字符分割器父类


# 辅助函数：按正则分隔符切分文本，并在保留分隔符时把标点粘回上一句的末尾
def _split_text_with_regex_from_end(
        text: str, separator: str, keep_separator: bool
) -> List[str]:
    # 如果传入了非空分隔符，则按该分隔符切分
    if separator:
        # 如果需要保留标点符号（例如把句号留在句尾）
        if keep_separator:
            # 用小括号包裹正则：切分的同时把匹配到的分隔符也作为元素保留在列表里
            # 例如 "你好。世界！哈哈" -> ["你好", "。", "世界", "！", "哈哈"]（偶数位是正文，奇数位是标点）
            _splits = re.split(f"({separator})", text)
            # ["你好。", "世界！"]
            # _splits[0::2] 取所有正文，_splits[1::2] 取所有标点，zip 两两配对并拼接回 ["你好。", "世界！"]
            splits = ["".join(i) for i in zip(_splits[0::2], _splits[1::2])]
            # 如果总长度是奇数，说明最后多出一段没有标点结尾的尾巴（如 "哈哈"），把它补回列表末尾
            if len(_splits) % 2 == 1:
                splits += _splits[-1:]
        else:
            # 不保留分隔符时，直接按正则切分（标点会被丢弃）
            splits = re.split(separator, text)
            # ["你好", "世界"]
    else:
        # 如果分隔符是空字符串 ""，则直接拆成单个字符列表
        splits = list(text)
    # 过滤掉空字符串后返回结果列表
    return [s for s in splits if s != ""]


# 自定义中文递归文本分割器，继承自 LangChain 的 RecursiveCharacterTextSplitter
class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    def __init__(
            self,
            separators: Optional[List[str]] = None,  # 可选：自定义分隔符优先级列表
            keep_separator: bool = True,             # 是否保留分隔符（默认保留在句尾）
            is_separator_regex: bool = True,         # 分隔符是否按正则表达式解析（默认开启）
            **kwargs: Any,                           # 接收 chunk_size、chunk_overlap 等传给父类的参数
    ) -> None:
        """Create a new TextSplitter."""
        # 调用父类构造函数，初始化 chunk_size、chunk_overlap、keep_separator 等基础属性
        super().__init__(keep_separator=keep_separator, **kwargs)
        # 如果外部未传 separators，则使用默认的 6 级中文标点优先级列表（从粗到细）
        self._separators = separators or [
            "\n\n",            # 第1级：空行（大段落）
            "\n",              # 第2级：单个换行
            "。|！|？",         # 第3级：中文句号/感叹号/问号（| 在正则中表示“或”）
            "\.\s|\!\s|\?\s",  # 第4级：英文句号/感叹号/问号后接空白符
            "；|;\s",          # 第5级：中英文分号
            "，|,\s"           # 第6级：中英文逗号
        ]
        # 记录是否启用正则模式
        self._is_separator_regex = is_separator_regex

    # 核心递归切分方法：先用最粗的分隔符切，超长片段再用更细的分隔符递归切
    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Split incoming text and return chunks."""
        final_chunks = []  # 存放最终切好的所有文本块
        # 默认先取列表里最细的最后一个分隔符作为兜底
        separator = separators[-1]
        new_separators = []  # 存放比当前选中分隔符更细的备用分隔符列表
        # 从左到右（从粗到细）遍历分隔符，找到第一个在文本中存在的分隔符
        for i, _s in enumerate(separators):
            # 若关闭正则模式，用 re.escape 把特殊符号转义为普通字符
            _separator = _s if self._is_separator_regex else re.escape(_s)
            # 若遇到空字符串 ""，直接选它并停止查找
            if _s == "":
                separator = _s
                break
            # 如果当前文本里包含该分隔符，就选用它，并把剩余更细的分隔符留给下一次递归
            if re.search(_separator, text):
                separator = _s
                new_separators = separators[i + 1:]
                break

        # 确定最终传给正则切分函数的分隔符模式
        _separator = separator if self._is_separator_regex else re.escape(separator)
        # 用选中的分隔符执行一轮切分，得到片段列表 splits
        splits = _split_text_with_regex_from_end(text, _separator, self._keep_separator)

        # 开始合并短片段，并对仍然超长的片段递归切分
        _good_splits = []  # 临时“合格筐”，暂存长度小于 chunk_size 的短片段
        # 如果前面已经把标点粘在句尾，合并时就不用再插分隔符（传 ""）
        _separator = "" if self._keep_separator else separator
        for s in splits:
            # 情况1：当前片段长度小于 chunk_size，先放进合格筐攒着，等会儿一起合并
            if self._length_function(s) < self._chunk_size:
                _good_splits.append(s)
            else:
                # 情况2：当前片段依然超长（>= chunk_size）
                # 先把之前筐里攒好的短片段调用父类 _merge_splits 合并打包（带 chunk_overlap 重叠）
                if _good_splits:
                    merged_text = self._merge_splits(_good_splits, _separator)
                    final_chunks.extend(merged_text)  # 加入最终结果
                    _good_splits = []                 # 清空合格筐
                # 如果已经没有更细的分隔符可用，只能直接保留这个超长片段
                if not new_separators:
                    final_chunks.append(s)
                else:
                    # 还有更细的分隔符：递归调用 _split_text，用更细的刀继续切 s
                    other_info = self._split_text(s, new_separators)
                    final_chunks.extend(other_info)
        # 循环结束后，把筐里最后剩下的短片段也合并打包进最终结果
        if _good_splits:
            merged_text = self._merge_splits(_good_splits, _separator)
            final_chunks.extend(merged_text)
        # 清洗结果：去掉首尾空白、把连续多个换行压缩成单个换行，并丢弃空块
        return [re.sub(r"\n{2,}", "\n", chunk.strip()) for chunk in final_chunks if chunk.strip()!=""]


# 仅在直接运行本文件时执行以下测试代码
if __name__ == "__main__":
    # 实例化中文递归分割器：每块最多 150 字，相邻块重叠 10 字
    text_splitter = ChineseRecursiveTextSplitter(
        keep_separator=True,
        is_separator_regex=True,
        chunk_size=150,
        chunk_overlap=10
    )
    # 准备一段测试长文本
    ls = [
        """中国对外贸易形势报告（75页）。前 10 个月，一般贸易进出口 19.5 万亿元，增长 25.1%， 比整体进出口增速高出 2.9 个百分点，占进出口总额的 61.7%，较去年同期提升 1.6 个百分点。其中，一般贸易出口 10.6 万亿元，增长 25.3%，占出口总额的 60.9%，提升 1.5 个百分点；进口8.9万亿元，增长24.9%，占进口总额的62.7%， 提升 1.8 个百分点。加工贸易进出口 6.8 万亿元，增长 11.8%， 占进出口总额的 21.5%，减少 2.0 个百分点。其中，出口增 长 10.4%，占出口总额的 24.3%，减少 2.6 个百分点；进口增 长 14.2%，占进口总额的 18.0%，减少 1.2 个百分点。此外， 以保税物流方式进出口 3.96 万亿元，增长 27.9%。其中，出 口 1.47 万亿元，增长 38.9%；进口 2.49 万亿元，增长 22.2%。前三季度，中国服务贸易继续保持快速增长态势。服务 进出口总额 37834.3 亿元，增长 11.6%；其中服务出口 17820.9 亿元，增长 27.3%；进口 20013.4 亿元，增长 0.5%，进口增 速实现了疫情以来的首次转正。服务出口增幅大于进口 26.8 个百分点，带动服务贸易逆差下降 62.9%至 2192.5 亿元。服 务贸易结构持续优化，知识密集型服务进出口 16917.7 亿元， 增长 13.3%，占服务进出口总额的比重达到 44.7%，提升 0.7 个百分点。 二、中国对外贸易发展环境分析和展望 全球疫情起伏反复，经济复苏分化加剧，大宗商品价格 上涨、能源紧缺、运力紧张及发达经济体政策调整外溢等风 险交织叠加。同时也要看到，我国经济长期向好的趋势没有 改变，外贸企业韧性和活力不断增强，新业态新模式加快发 展，创新转型步伐提速。产业链供应链面临挑战。美欧等加快出台制造业回迁计 划，加速产业链供应链本土布局，跨国公司调整产业链供应 链，全球双链面临新一轮重构，区域化、近岸化、本土化、 短链化趋势凸显。疫苗供应不足，制造业“缺芯”、物流受限、 运价高企，全球产业链供应链面临压力。 全球通胀持续高位运行。能源价格上涨加大主要经济体 的通胀压力，增加全球经济复苏的不确定性。世界银行今年 10 月发布《大宗商品市场展望》指出，能源价格在 2021 年 大涨逾 80%，并且仍将在 2022 年小幅上涨。IMF 指出，全 球通胀上行风险加剧，通胀前景存在巨大不确定性。""",
        ]
    # 遍历测试文本，执行切分并逐块打印查看效果
    for inum, text in enumerate(ls):
        print(inum)
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            print(chunk)
