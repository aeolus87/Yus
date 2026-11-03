from pathlib import Path
import json,re
P=Path(__file__).parent
revisions=json.loads((P/'source-manifest.json').read_text())['repositories']
outputs={
    'list_products':'Read-only. JSON text array of id, name, sku, price, stock_status, permalink. Default per_page=10. Configured WooCommerce REST v3 store and credentials required.',
    'list_orders':'Read-only. JSON text array of id, number, status, total, currency, date_created, customer (billing email). Default per_page=10. Configured WooCommerce REST v3 store and credentials required.',
    'sales_report':'Read-only. JSON text of WooCommerce API response. Default period=week. Configured WooCommerce REST v3 store and credentials required.',
    'get_product':'Read-only. JSON text of one product projected to requested fields or defaults, with brands also in handler defaults. Configured WooCommerce REST v3 store and credentials required.',
    'get_order':'Read-only. JSON text of one order projected to requested fields or defaults. Configured WooCommerce REST v3 store and credentials required.',
    'delete_order':'JSON text of API response projected to fields or defaults: id,number,status,date_created,total,customer_id,billing,line_items,subtotal,total_tax,shipping_total,discount_total,shipping,payment_method,payment_method_title,customer_note. Requires write-enabled server and store credentials.',
    'list_order_notes':'JSON text of API notes array projected to requested fields or defaults. Configured WooCommerce REST v3 store and credentials required.',
    'list_order_refunds':'JSON text with data (projected refunds) and pagination (total, totalPages, currentPage, perPage). Configured WooCommerce REST v3 store and credentials required.',
}
records=[]
for name,file,ids in [
    ('wppoland','src/index.ts',['list_products','list_orders','sales_report']),
    ('amit','src/tools/products.ts',['get_product']),
    ('amit','src/tools/orders.ts',['get_order','delete_order']),
    ('amit','src/tools/order-notes.ts',['list_order_notes']),
    ('amit','src/tools/refunds.ts',['list_order_refunds']),
]:
    raw=(P/'sources'/name/file).read_text()
    for tool in ids:
        start=re.search(r"""server\.registerTool\(\s*['"]"""+tool+r"""['"]""",raw).start()
        reg=raw[start:]
        d=re.search(r"""description:\s*(['"])(.*?)\1""",reg,re.S)[2]
        anns=re.search(r'annotations:\s*(\{[^}]+\})',reg[:reg.index('inputSchema:')])
        body=reg[reg.index('inputSchema:'):reg.index('\n    },')]
        sch=re.sub(r'\s*\n\s*',' ',body)
        sch=re.sub(r'\s+\.', '.',sch)
        txt='\n'.join([tool,d,sch]+(['Annotations: '+anns[1]] if anns else [])+[outputs[tool]])
        records.append({'id':tool,'text':txt,'native_description':d,'native_input_schema':body,'output_source_note':outputs[tool],'source_path':f'sources/{name}/{file}','source_line':raw[:start].count('\n')+1,'provenance':revisions[name]})
(P/'contracts.json').write_text(json.dumps(records,indent=2)+'\n')
