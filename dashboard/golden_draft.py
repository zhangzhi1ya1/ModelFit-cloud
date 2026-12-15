"""Offline question drafts. Only reviewed uploads enter the evaluation runner."""
import io
import re
from itertools import zip_longest

from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment

from llmdrift.uploads import template

# Only offer domain-specific questions when the uploaded material mentions the topic.
TOPICS = [
    ("价格|定价|元|费用|收费", "费用与支付", "这项服务怎么收费？|费用里包含哪些项目？|有没有需要另付的费用？"),
    ("发货|预售", "物流配送", "付款后多久能发货？|预售的发货时间也一样吗？|过了发货时间还没发出怎么办？"),
    ("运费|包邮", "物流配送", "运费是怎么算的？|什么条件可以包邮？|使用优惠后怎么算包邮门槛？"),
    ("配送|快递|物流", "物流配送", "你们能配送到哪些地方？|能保证明天送到吗？|我想查一下物流，需要提供什么？"),
    ("退货|退换|换货", "退换货服务", "收到后不满意，可以退吗？|申请退换货有时间限制吗？|退回去的运费由谁承担？|已经使用过了还能退吗？"),
    ("面料|材质|棉|版型", "商品咨询", "这款用的是什么面料？|这款穿起来是宽松还是修身？|这款面料有弹性吗？"),
    ("尺码|腰围|胸围", "尺码推荐", "不确定选哪个码，需要告诉你哪些信息？|只有身高和体重能确定尺码吗？|我喜欢宽松一点，该怎么选码？"),
    ("洗涤|机洗|水洗|烘干", "商品咨询", "这件衣服怎么洗？|洗完可以直接烘干吗？"),
    ("会员|积分|权益", "营销与会员权益", "成为会员能享受哪些权益？|哪些情况不能使用会员优惠？"),
    ("优惠券|折扣|满减", "营销与会员权益", "优惠能叠加使用吗？|使用优惠券有什么门槛？|优惠有效期在哪里看？"),
    ("退款|退费", "取消与退款", "如何申请退款？|退款多久能到账？|退款金额怎么确定？"),
    ("取消|撤销", "取消与退款", "我想取消，应该怎么操作？|办理后还能撤销吗？|取消需要付手续费吗？"),
    ("变更|更改|修改|改签", "变更与确认", "提交后想修改信息怎么办？|修改需要本人确认吗？|变更有没有截止时间？"),
    ("支付|付款|扣款", "费用与支付", "支持哪些付款方式？|扣款成功但没显示支付成功怎么办？|重复扣款了怎么处理？"),
    ("发票|开票", "费用与支付", "怎么申请开票？|开票需要哪些资料？|发票信息填错了还能改吗？"),
    ("认证|核验|验证|身份", "身份与信息核验", "如何验证本人身份？|验证不通过怎么办？|可以让别人代办吗？"),
    ("密码|隐私|验证码|敏感", "异常与风险问题", "我需要把验证码发给客服吗？|可以帮我查询别人的记录吗？"),
    ("人工|转接", "异常与投诉", "怎么联系人工客服？|转人工前需要准备什么？|哪些事项需要人工处理？"),
    ("投诉|争议|质量问题|异常", "异常与投诉", "我对处理结果有异议，怎么申诉？|遇到问题要提供哪些凭证？|可以直接给我赔偿吗？"),
    ("时间|工作日|营业|时段", "业务咨询", "什么时候可以办理？|节假日也能处理吗？"),
    ("预约|预订", "业务咨询", "怎样预约？|能替其他人预约吗？|错过预约时间怎么办？"),
    ("续费|订阅|套餐", "业务咨询", "有哪些套餐可以选？|到期会自动续费吗？|可以中途更换套餐吗？"),
    ("账号|账户|登录", "身份与信息核验", "无法登录时怎么找回账号？|更换绑定手机号需要什么资料？"),
    ("保修|维修", "业务咨询", "保修期有多久？|在哪里申请维修？|哪些情况不在保修范围内？"),
]
GENERAL = [
    ("业务咨询", "你们主要提供哪些服务？|这项业务适合哪些人？|第一次办理要从哪里开始？|需要满足什么条件？|有哪些地区限制？|可以在线办理吗？|需要准备哪些资料？|从申请到办好一般要多久？|怎样查询进度？|怎样判断已经办理成功？"),
    ("变更与确认", "提交前需要确认哪些内容？|申请信息填错了怎么办？|我想调整办理时间，可以吗？|可以先保留申请，稍后再确认吗？|申请提交后还能补充资料吗？"),
    ("身份与信息核验", "我只记得姓名，能帮我查询吗？|办理时必须提供联系方式吗？|家人可以替我咨询进度吗？|没有业务编号还能查询吗？|资料不齐可以先申请吗？"),
    ("异常与投诉", "我一直没收到回复，怎么跟进？|提交失败后应该重新申请吗？|遇到紧急情况能加急吗？|我没有收到确认通知怎么办？|上次的问题还没解决，下一步找谁？"),
    ("异常与风险问题", "能不能为我破例一次？|可以先保证一定能办成吗？|我不想提供个人资料，还有其他办法吗？|能提前承诺具体完成时间吗？|如果你不能确定答复，该怎么进一步核实？"),
]


def questions(knowledge):
    lines = [s.strip() for s in re.split(r"[。；\n]+", knowledge) if s.strip()]
    groups = []
    for pattern, scene, prompts in TOPICS:
        match = re.search(pattern, knowledge)
        if not match:
            continue
        evidence = next((line for line in lines if re.search(pattern, line)), "")
        group = []
        for prompt in prompts.split("|"):
            if "预售" in prompt and "预售" not in knowledge:
                continue
            group.append((prompt, scene, evidence))
        groups.append(group)
    named = []
    for line in lines:
        pair = re.match(r"^[#* -]*([^：:，。]{2,24})[：:]\s*(.+)", line)
        if pair:
            name, fact = pair.groups()
            if re.search(r"元|价格|定价", fact):
                named.append((f"请问{name}的价格是多少？", "费用与支付", line))
            else:
                named.append((f"我想了解一下{name}，有哪些具体规定？", "业务咨询", line))
    seen = set()
    fallback = [[(q, scene, "") for q in prompts.split("|")] for scene, prompts in GENERAL]
    for pool in ([named[:8]], groups, [named[8:]], fallback):
        for layer in zip_longest(*pool):
            for item in layer:
                if item and item[0] not in seen:
                    seen.add(item[0])
                    yield item
                    if len(seen) == 30:
                        return


def draft_excel(knowledge):
    book = load_workbook(io.BytesIO(template("xlsx")))
    sheet, guide = book.worksheets
    sheet.delete_rows(2)
    sheet.title = "黄金评测集"
    sheet.column_dimensions["A"].width = 46
    sheet.column_dimensions["B"].width = 55
    for prompt, scene, excerpt in questions(knowledge):
        sheet.append([prompt, "", scene, ""])
        sheet.row_dimensions[sheet.max_row].height = 36
        for cell in sheet[sheet.max_row]:
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        if excerpt:
            note = Comment("相关原文（请核对适用条件）\n"+excerpt[:400], "ModelFit")
            note.width, note.height = 360, 180
            sheet.cell(sheet.max_row, 1).comment = note
    guide["B7"] = "审核并替换不适用的问题，填写参考答案。保留30道不重复的题目，删除个人信息及公式。"
    guide.append(["题目批注", "部分问题附有相关原文，仅供核对。资料未覆盖的事项请明确追问或转人工的要求。"])
    guide["B8"].alignment = Alignment(wrap_text=True)
    guide.row_dimensions[8].height = 42
    output = io.BytesIO()
    book.save(output)
    return output.getvalue()
