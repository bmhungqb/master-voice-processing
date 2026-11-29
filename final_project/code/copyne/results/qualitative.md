# CopyNE Qualitative Examples (AISHELL-1)

## A. Wins: CopyNE fixes named entities missed by baseline / attention-only decoding

### Win 1: `BAC009S0764W0179` (NEs: `国务院发展研究中心市场经济研究所, 邓郁松`)
- **Gold:** `国务院发展研究中心市场经济研究所副所长邓郁松认为`
- **CTC greedy:** `国务院发展研究中心市场经济研究所副所长邓玉松认为`
- **Attention (no dict):** `国务院发展研究中心市场经济研究所副所长等育松认为`
- **Attention (+dict):** `国务院发展研究中心市场经济研究所副所长邓玉松认为`
- **CopyNE (`copy_attention`):** `国务院发展研究中心市场经济研究所副所长邓郁松认为`

### Win 2: `BAC009S0764W0205` (NEs: `王颖春, 国家发改委`)
- **Gold:** `本报记者王颖春国家发改委近日发出通知`
- **CTC greedy:** `本报记者王颖春国佳发改委近日发出通知`
- **Attention (no dict):** `本报记者王莹春国家发改委近日发出通知`
- **Attention (+dict):** `本报记者王莹春国家发改委近日发出通知`
- **CopyNE (`copy_attention`):** `本报记者王颖春国家发改委近日发出通知`

### Win 3: `BAC009S0764W0281` (NEs: `拓朗`)
- **Gold:** `合并拓朗之后将推出新的产品`
- **CTC greedy:** `合并特朗之后将推出新的产品`
- **Attention (no dict):** `合并特朗之后将推出新的产品`
- **Attention (+dict):** `合并拓览之后将推出新的产品`
- **CopyNE (`copy_attention`):** `合并拓朗之后将推出新的产品`

### Win 4: `BAC009S0764W0284` (NEs: `微芯片科技公司`)
- **Gold:** `微芯片科技公司表示`
- **CTC greedy:** `微芯片科技公司表示`
- **Attention (no dict):** `微信片科技公司表示`
- **Attention (+dict):** `微信片科技公司表示`
- **CopyNE (`copy_attention`):** `微芯片科技公司表示`

### Win 5: `BAC009S0764W0292` (NEs: `高德纳咨询公司, 马克黄`)
- **Gold:** `高德纳咨询公司分析师马克黄说`
- **CTC greedy:** `高德纳咨询公司分析师马克黄说`
- **Attention (no dict):** `高德纳咨询公司分析师马克煌说`
- **Attention (+dict):** `高德纳咨询公司分析师马克煌说`
- **CopyNE (`copy_attention`):** `高德纳咨询公司分析师马克黄说`

### Win 6: `BAC009S0764W0449` (NEs: `中科院紫金山天文台`)
- **Gold:** `中科院紫金山天文台公布了一零月天象`
- **CTC greedy:** `中科院紫金山天文台公布了一零月天向`
- **Attention (no dict):** `中科院死金山天文台公布了一零月天象`
- **Attention (+dict):** `中科院死金山天文台公布了一零月天象`
- **CopyNE (`copy_attention`):** `中科院紫金山天文台公布了一零月天象`

## B. Honest Failures / False Copies

### Failure 1 (`test-ne` regression): `BAC009S0764W0218` (NEs: `发改委`)
- **Gold:** `发改委多渠道筹集保障房建设资金到`
- **CTC greedy:** `发改委多渠道筹集保障房建设司金道`
- **Attention (no dict):** `发改委多渠道筹集保障房建设资金到`
- **Attention (+dict):** `发改委多渠道筹集保障房建设司金到`
- **CopyNE (`copy_attention`):** `发改委多渠道筹集保障房建设司金到`

### Failure 2 (`test_addne` non-NE false alarm): `BAC009S0764W0122` (spurious dict match: `孙杨`)
- **Gold (no NEs):** `一二线城市虽然也处于调整中`
- **Attention (no dict):** `一二线城市虽然也处于调整中`
- **CopyNE (`copy_attention`):** `一二线城市孙杨也处于调整中`
