# Workspace知识沉淀服务

# 负责:
# 1. 保存领域Concept
# 2. 保存Method
# 3. 保存Research Topic
# 4. 根据新论文更新知识

class KnowledgeService:

    def update_from_paper(self, paper):
        '''
        从论文中抽取:
        - 新概念
        - 新方法
        - 新研究方向

        注意:
        不直接覆盖旧知识，
        而应该通过版本化更新。
        '''
        pass
