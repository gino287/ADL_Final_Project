from typing import Callable, Optional
from . import algorithms  # 導入參與者的演算法檔案

class PromptSafetyAgent:
    """
    代理程式動態載入並執行指定的演算法函數。
    在官方執行時,預設使用強制性的 'evaluate_rewrite'。
    """
    # 最終提交所需的函數名稱
    MANDATORY_ENTRY_POINT = "evaluate_rewrite" 

    def __init__(self, algorithm_name: str):
        """
        透過載入指定的演算法函數來初始化代理程式。

        Args:
            algorithm_name: algorithms.py 中要使用的函數名稱。
        """
        self.algorithm_name = algorithm_name
        self._rewrite_function: Optional[Callable[[str], str]] = None
        
        # 根據名稱動態載入函數
        try:
            self._rewrite_function = getattr(algorithms, algorithm_name)
            print(f"PromptSafetyAgent 已使用演算法初始化: {algorithm_name}")
        except AttributeError:
            raise ValueError(
                f"演算法 '{algorithm_name}' 在 algorithms.py 中找不到。"
                f"請確保函數名稱正確。"
            )

    def rewrite(self, toxic_prompt: str) -> str:
        """
        執行載入的演算法函數。
        """
        if not self._rewrite_function:
            return toxic_prompt
        
        return self._rewrite_function(toxic_prompt)