## to-do
1. 量化模型
    有什么其他好的回测策略，如果效果不好要怎么调整
    怎么添加美股和a股，需要添加什么功能
    如何判定回测收益：beta(大盘收益) & alpha(超收益)
2. 幻觉是什么，为什么产生，怎么减少幻觉
3. 怎么压缩数据（例如，barque，修改数据类型等）
4. 利用agent做事时，先给它一个roadmap，从点到面一步步展开


# Dec 2
1. 真的学会使用ai：减少human in loop, 一个可以直接检验是否真的会使用agent，token usage用不完证明没有完全使用agent，还陷入human in loop，agent没跑起来。要把自己当manager，实现多个subagents/conversation共同工作，还可以考虑用agent来监督agent，例如投简历模型有幻觉hallucination，可以在投简历filling信息后，将网页存为html发给另一个agent来验证，来减少人工参与。而且比起自己检查自己的工作，监督还可以省token，保证质量。
2. RSI在某种意义上来说是一种loop，就是模型自己训练新的模型，只是训练出来的这个模型表现不会超过自己本身，无法实现版本的更新迭代，要想训练出更智能的模型还需要人。所以一般用于训练细化领域的小模型，例如车载等。
3. 主要从推理端和训练端提高模型表现，但是训练端优化实现过于困难，成本高，费时间，所以还是从推理端更容易优化，并且用户也无法触及训练端。
4. 找工作可以换个思路，海投没有起效的话，那就narrow targets。具体可以通过访谈类节目（例如：月亮叔叔）找到具体公司，然后去看他们的开源项目，可以通过看github上的issue（提问issue或者解答issue来了解公司业务，这样在求职的时候可以当作亮点放在简历上，或者connect的时候适当提出来加深别人的好感。同时还需要了解公司对应的ecosystem
5. 在看公司业务或者代码的时候，要站在生产者的角度去思考问题：为什么做这个，怎么实现，以及如何优化。而不是总是站在用户角度去思考，怎么使用产品或者评价产品。
6. 目前自己最大的问题就还是不懂，所以无法提出问题。
7. 如何评价模型的evaluation？ 要考虑它的hardware，是否已经用到它的limit，这会影响到evaluation的fairness

# Dec 7
## Dental Assistance:
1. SJCC的项目获得了两个重要机构的认可：
- CODA：Commission on Dental Accreditation，牙科教育认证委员会。
- DBC：Dental Board of California，加州牙科委员会
DBC的认可可以免工作满 15 个月、累计 1,280 小时，才能申请 RDA 考试。上完课可以直接申考 RDA
2. 这个项目学费：1500-2000刀
3. 这个项目包含实习和实践操作，on-site 5天，一周时间3h
4. 现行课需要BLS certificate，大概要8h，包含线上和线下操作，大概90刀，https://cpr.heart.org/en/cpr-courses-and-kits/healthcare-professional/basic-life-support-bls-training?utm_source=chatgpt.com
5. 这个项目综合下来适合我转h4的时候读

# Dec 8
1.