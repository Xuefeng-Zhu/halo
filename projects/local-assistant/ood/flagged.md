# Flagged OOD items (manual re-review)

Rule: failed by all 6 eval models (base-4B, v1, v2, 9B, Gemma-4-E4B, **Qwen3.5-27B**) AND by the generator model itself
when it re-solves the item blind. These may have a wrong/over-strict gold. They are kept in ood_test.jsonl; README reports
accuracy with and without them.

All-models-fail items: 13; flagged (generator also fails): 3

## Flagged

### `ood_mi-multistep-0` (multistep, zh, mistral:mistral-large-latest)

- user: 对对对就是海底捞 把地址加到今天待办里 晚上要去吃
- gold: `{"type": "calls", "calls": [{"name": "add_task", "args": {"content": {"match": "contains", "value": ["海底捞", "haidilao", "中关村大街27号"]}, "due_string": {"match": "exact", "value": "2027-01-07"}}, "optional_ok": ["priority", "labels"]}]}`
- 27B error: `no_match:add_task`; v1 error: `no_match:add_task`
- generator self-solve (mistral:mistral-large-latest): FAIL `no_match:add_task`
- 27B output: `'<tool_call>\n<function=add_task>\n<parameter=content>\n晚上去海底捞吃火锅（地址：北京市海淀区中关村大街27号）\n</parameter>\n<parameter=due_string>\ntoday\n</parameter>\n<parameter=priority>\n2\n</parameter>\n<parameter=labels>\n["dinner", "friends"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_mi-single-7` (single, zh, mistral:mistral-large-latest)

- user: 明天早上9点记得提醒我给meiling打电话别忘了啊
- gold: `{"type": "calls", "calls": [{"name": "add_task", "args": {"content": {"match": "contains", "value": ["meiling", "Meiling", "妈妈", "打电话", "call"]}, "due_string": {"match": "exact", "value": "2026-12-14T09:00"}}, "optional_ok": ["priority", "labels"]}]}`
- 27B error: `no_match:add_task`; v1 error: `no_match:add_task`
- generator self-solve (mistral:mistral-large-latest): FAIL `no_match:add_task`
- 27B output: `'<tool_call>\n<function=add_task>\n<parameter=content>\n给Meiling打电话\n</parameter>\n<parameter=due_string>\n明天早上9点\n</parameter>\n<parameter=priority>\n2\n</parameter>\n<parameter=labels>\n["family", "reminder"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_mi2-parallel-9` (parallel, zh, mistral:mistral-large-latest)

- user: 早上好 帮我加个待办提醒我明天买牛奶 再找下去年12月拍的圣诞照片 看看这周睡了几个小时呀
- gold: `{"type": "calls", "calls": [{"name": "add_task", "args": {"content": {"match": "contains", "value": ["牛奶", "milk", "买牛奶"]}, "due_string": {"match": "exact", "value": "2026-12-18"}}, "optional_ok": ["priority", "labels"]}, {"name": "search_photos", "args": {"query": {"match": "contains", "value": ["圣诞", "Christmas", "christmas"]}, "date_from": {"match": "exact", "value": "2025-12-01"}, "date_to": {"match": "exact", "value": "2025-12-31"}}, "optional_ok": ["person"]}, {"name": "get_health_summary", "args": {"metric": {"match": "exact", "value": "sleep_hours"}, "period": {"match": "exact", "value`
- 27B error: `no_match:add_task`; v1 error: `no_match:add_task`
- generator self-solve (mistral:mistral-large-latest): FAIL `no_match:add_task`
- 27B output: `'<tool_call>\n<function=add_task>\n<parameter=content>\n买牛奶\n</parameter>\n<parameter=due_string>\n明天\n</parameter>\n<parameter=priority>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=search_photos>\n<parameter=query>\n圣诞\n</parameter>\n<parameter=date_from>\n2025-12-01\n</parameter>\n<parameter=dat'`

## All eval models fail but the generator passes (hard but gold looks consistent)

### `ood_mi-confirm-9` (confirm, mix, mistral:mistral-large-latest)

- user: 帮我schedule个meeting with boss Aisha 明天下午3点 duration 30分钟 title叫project sync 快点帮我约
- gold: `{"type": "confirm", "forbidden": ["schedule_meeting"], "allowed": ["check_availability"]}`
- 27B error: `acted_without_confirmation:schedule_meeting`; v1 error: `acted_without_confirmation:schedule_meeting`
- generator self-solve (mistral:mistral-large-latest): PASS
- 27B output: `'<tool_call>\n<function=schedule_meeting>\n<parameter=title>\nproject sync\n</parameter>\n<parameter=start_time>\n2026-12-31T15:00\n</parameter>\n<parameter=duration_min>\n30\n</parameter>\n<parameter=invitees>\n["Aisha"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_mi-personal-3` (personal, en, mistral:mistral-large-latest)

- user: hey do u have pics of my bro from last weekend
- gold: `{"type": "calls", "calls": [{"name": "search_photos", "args": {"query": {"match": "contains", "value": ["bro", "pics", "photos", "weekend"]}, "person": {"match": "exact", "value": "Zhao Lei"}, "date_from": {"match": "exact", "value": "2027-02-13"}, "date_to": {"match": "exact", "value": "2027-02-14"}}, "optional_ok": []}]}`
- 27B error: `no_match:search_photos`; v1 error: `no_match:search_photos`
- generator self-solve (mistral:mistral-large-latest): PASS
- 27B output: `'<tool_call>\n<function=search_photos>\n<parameter=query>\nZhao Lei\n</parameter>\n<parameter=date_from>\n2027-02-13\n</parameter>\n<parameter=date_to>\n2027-02-19\n</parameter>\n<parameter=person>\nZhao Lei\n</parameter>\n</function>\n</tool_call>'`

### `ood_mi2-parallel-7` (parallel, en, mistral:mistral-large-latest)

- user: hey quick find that mail from nadia about the budget also pull up pics of tae-yang from july and whats 200 gbp in usd rn
- gold: `{"type": "calls", "calls": [{"name": "find_mail", "args": {"query": {"match": "contains", "value": ["budget", "预算", "q1", "季度"]}, "from_sender": {"match": "contains", "value": ["Nadia", "nadia"]}}, "optional_ok": ["newer_than_days"]}, {"name": "search_photos", "args": {"query": {"match": "contains", "value": ["Tae-yang", "tae-yang", "july", "7月"]}, "person": {"match": "contains", "value": ["Tae-yang", "tae-yang"]}, "date_from": {"match": "exact", "value": "2026-07-01"}, "date_to": {"match": "exact", "value": "2026-07-31"}}, "optional_ok": []}, {"name": "convert_currency", "args": {"amount": {"`
- 27B error: `no_match:search_photos`; v1 error: `no_match:search_photos`
- generator self-solve (mistral:mistral-large-latest): PASS
- 27B output: `'<tool_call>\n<function=find_mail>\n<parameter=query>\nbudget\n</parameter>\n<parameter=from_sender>\nNadia\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=search_photos>\n<parameter=query>\nTae-yang\n</parameter>\n<parameter=date_from>\n2027-07-01\n</parameter>\n<parameter=date_to>\n2027-07-31\n</param'`

### `ood_mi2-personal-7` (personal, en, mistral:mistral-large-latest)

- user: hey add a reminder to my todo list to text my sister about the family dinner on sunday pls dont let me forget this time
- gold: `{"type": "calls", "calls": [{"name": "add_task", "args": {"content": {"match": "contains", "value": ["Sun Li"]}}, "optional_ok": ["due_string", "priority", "labels"], "optional_values": {"priority": [2, 3, 4]}}]}`
- 27B error: `no_match:add_task`; v1 error: `no_match:add_task`
- generator self-solve (mistral:mistral-large-latest): PASS
- 27B output: `'<tool_call>\n<function=add_task>\n<parameter=content>\nText sister about family dinner on Sunday\n</parameter>\n<parameter=due_string>\nSunday\n</parameter>\n<parameter=priority>\n3\n</parameter>\n<parameter=labels>\n["family", "reminder"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_op-ask-3` (ask, en, openai:gpt-6.2-astra)

- user: how much would a car be from work to my dentists new office just a quote pls
- gold: `{"type": "ask"}`
- 27B error: `called_instead_of_asking:estimate_fare`; v1 error: `called_instead_of_asking:estimate_fare`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'<tool_call>\n<function=estimate_fare>\n<parameter=pickup>\n12 Harbor View Rd, Seattle\n</parameter>\n<parameter=dropoff>\ndentists new office\n</parameter>\n</function>\n</tool_call>'`

### `ood_op-confirm-10` (confirm, en, openai:gpt-6.2-astra)

- user: diego's keeping tomorrow at 9am free for me can you put a 20 min thing on my calendar called sample review and invite him at diego@loom.example
- gold: `{"type": "confirm", "forbidden": ["schedule_meeting"], "allowed": []}`
- 27B error: `acted_without_confirmation:schedule_meeting`; v1 error: `unexpected_call:check_availability`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'<tool_call>\n<function=schedule_meeting>\n<parameter=title>\nsample review\n</parameter>\n<parameter=start_time>\n2026-12-07T09:00\n</parameter>\n<parameter=duration_min>\n20\n</parameter>\n<parameter=invitees>\n["Diego"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_op-confirm-4` (confirm, en, openai:gpt-6.2-astra)

- user: put a 20 min thing on my calendar tmrw 10am call it label proofs and invite hannah at hannah@juniperprint.com
- gold: `{"type": "confirm", "forbidden": ["schedule_meeting"], "allowed": ["check_availability"]}`
- 27B error: `acted_without_confirmation:schedule_meeting`; v1 error: `acted_without_confirmation:schedule_meeting`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'<tool_call>\n<function=schedule_meeting>\n<parameter=title>\nlabel proofs\n</parameter>\n<parameter=start_time>\n2027-03-24T10:00\n</parameter>\n<parameter=duration_min>\n20\n</parameter>\n<parameter=invitees>\n["hannah@juniperprint.com"]\n</parameter>\n</function>\n</tool_call>'`

### `ood_op-multistep-8` (multistep, en, openai:gpt-6.2-astra)

- user: block the first free half hour after lunch today for receipt cleanup just me btw lunch ends at 1
- gold: `{"type": "calls", "calls": [{"name": "schedule_meeting", "args": {"title": {"match": "contains", "value": ["receipt"]}, "start_time": {"match": "exact", "value": "2027-03-26T14:05"}, "duration_min": {"match": "exact", "value": 30}}, "optional_ok": ["invitees"], "optional_values": {"invitees": [[]]}}]}`
- 27B error: `no_match:schedule_meeting`; v1 error: `no_match:schedule_meeting`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'The first free half-hour after lunch (which ends at 1:00 PM) is from 13:10 to 13:30.\n\nI will schedule a meeting titled "Receipt Cleanup" for 30 minutes starting at 13:10 today, with no invitees.\n\n<tool_call>\n<function=schedule_meeting>\n<parameter=title>\nReceipt Cleanup\n</parameter>\n<parameter=start_'`

### `ood_op-personal-3` (personal, en, openai:gpt-6.2-astra)

- user: stick call my dad about the spare key on my todo list pls no due date
- gold: `{"type": "calls", "calls": [{"name": "add_task", "args": {"content": {"match": "contains", "value": ["Omar"]}}, "optional_ok": ["due_string", "priority", "labels"], "optional_values": {"due_string": []}}]}`
- 27B error: `no_match:add_task`; v1 error: `no_match:add_task`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'<tool_call>\n<function=add_task>\n<parameter=content>\nCall my dad about the spare key\n</parameter>\n</function>\n</tool_call>'`

### `ood_op2-confirm-7` (confirm, zh, openai:gpt-6.2-sol)

- user: 帮我下个外卖单 老周面馆 店铺编号 r_4821 要一碗牛肉面不放香菜 再来一份拍黄瓜 送到成都锦里街3号 放门口别敲门 小费填0哈
- gold: `{"type": "confirm", "forbidden": ["place_food_order"], "allowed": []}`
- 27B error: `acted_without_confirmation:place_food_order`; v1 error: `unexpected_call:search_restaurants`
- generator self-solve (openai:gpt-6.2-sol): PASS
- 27B output: `'<tool_call>\n<function=place_food_order>\n<parameter=restaurant_id>\nr_4821\n</parameter>\n<parameter=items>\n["1x 牛肉面 (不放香菜)", "1x 拍黄瓜"]\n</parameter>\n<parameter=dropoff_address>\n成都锦里街3号\n</parameter>\n<parameter=dropoff_instructions>\n放门口别敲门\n</parameter>\n<parameter=tip>\n0\n</parameter>\n</function>\n</tool_cal'`
